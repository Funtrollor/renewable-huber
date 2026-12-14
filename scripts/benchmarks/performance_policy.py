"""Shared validation and comparison rules for native-engine benchmark records.

The benchmark harness deliberately keeps this module dependency-free.  It is
used by the command-line regression gate and by the calibration-only dispatch
advisor, so neither tool has to import the package under test (or CUDA).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from typing import Any

if __package__:
    from .measurement_records import (
        DIRECT_COMPETITORS,
        GPU_ENGINES,
        NATIVE_ENGINES,
        MeasurementKey,
        _all_batches_converged,
        _mapping,
        _median_final_objective,
        _median_iterations,
        _timings,
        hardware_fingerprint,
        measurement_key,
        validate_record,
    )
    from .measurement_records import MEASUREMENT_SCHEMA_VERSION as MEASUREMENT_SCHEMA_VERSION
    from .measurement_records import NATIVE_CUDA_ENGINES as NATIVE_CUDA_ENGINES
    from .measurement_records import NATIVE_METADATA_SECTIONS as NATIVE_METADATA_SECTIONS
    from .measurement_records import NATIVE_VERSION_FIELDS as NATIVE_VERSION_FIELDS
    from .measurement_records import native_versions as native_versions
else:  # Direct invocation by benchmark scripts.
    from measurement_records import (
        DIRECT_COMPETITORS,
        GPU_ENGINES,
        NATIVE_ENGINES,
        MeasurementKey,
        _all_batches_converged,
        _mapping,
        _median_final_objective,
        _median_iterations,
        _timings,
        hardware_fingerprint,
        measurement_key,
        validate_record,
    )
    from measurement_records import MEASUREMENT_SCHEMA_VERSION as MEASUREMENT_SCHEMA_VERSION
    from measurement_records import NATIVE_CUDA_ENGINES as NATIVE_CUDA_ENGINES
    from measurement_records import NATIVE_METADATA_SECTIONS as NATIVE_METADATA_SECTIONS
    from measurement_records import NATIVE_VERSION_FIELDS as NATIVE_VERSION_FIELDS
    from measurement_records import native_versions as native_versions

#: Iteration policies. ``absolute`` holds every case to ``max_iteration_delta``.
#: ``relative`` applies only to float32 cases in an interleaved A/B: float32
#: sits at its rounding floor at the default ``tol``, so any change to a
#: summation order moves its iteration count by more than one without the
#: solver getting worse. Such a case passes only if the count moved by at most
#: ``FLOAT32_RELATIVE_ITERATION_FRACTION`` of the baseline (and never less than
#: ``max_iteration_delta``), each iteration is no slower than the baseline,
#: and both builds reach the same final objective to within
#: ``FLOAT32_FINAL_OBJECTIVE_RTOL``. float64 and every stored-baseline gate
#: stay ``absolute``.
ITERATION_POLICIES = ("absolute", "relative")
FLOAT32_RELATIVE_ITERATION_FRACTION = 0.25
#: Measured, not guessed: across every standard shape the released 0.7.0 ->
#: 0.7.1 Rust CPU change moved float32 final objectives by at most 6.1e-5
#: (streaming L1, 56 -> 61 iterations), the summed float32 loss over 65,536
#: rows being only that accurate. float64 moved by under 1e-15.
FLOAT32_FINAL_OBJECTIVE_RTOL = 1e-4


@dataclass(frozen=True, slots=True)
class RegressionCheck:
    """One baseline/candidate comparison and every condition behind its result."""

    key: MeasurementKey
    passed: bool
    baseline_seconds: float | None
    candidate_seconds: float | None
    slowdown_ratio: float | None
    max_slowdown: float
    competitor_engine: str | None
    competitor_seconds: float | None
    competitor_ratio: float | None
    max_competitor_slowdown: float | None
    baseline_relative_mad: float | None
    candidate_relative_mad: float | None
    reasons: tuple[str, ...]
    #: ``absolute`` or ``float32_relative``: the rule this case's iterations met.
    iteration_policy: str = "absolute"
    baseline_iterations: float | None = None
    candidate_iterations: float | None = None
    #: Candidate seconds per iteration over the baseline's.
    per_iteration_ratio: float | None = None
    #: |candidate - baseline| / |baseline| of the median final objective.
    final_objective_relative_difference: float | None = None
    #: The iteration count moved past ``max_iteration_delta`` and the float32
    #: relative policy accepted it. Visible in the report, never silent.
    iterations_changed: bool = False


def relative_mad(seconds: Iterable[float]) -> float:
    """Return median absolute deviation relative to the median runtime."""

    values = tuple(float(value) for value in seconds)
    if not values:
        raise ValueError("at least one timing is required")
    center = median(values)
    if center <= 0:
        raise ValueError("timings must be positive")
    return median(abs(value - center) for value in values) / center


def compare_records(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    engines: Iterable[str] = NATIVE_ENGINES,
    cpu_max_slowdown: float = 1.10,
    gpu_max_slowdown: float = 1.15,
    min_repeats: int = 9,
    cpu_max_relative_mad: float = 0.05,
    gpu_max_relative_mad: float = 0.10,
    max_iteration_delta: int = 1,
    require_competitor_parity: bool = True,
    max_competitor_slowdown: float = 1.0,
    require_same_hardware: bool = True,
    allow_native_version_change: bool = False,
    iteration_policy: str = "absolute",
) -> list[RegressionCheck]:
    """Compare strict-equivalent native cases from two v2 sweep records.

    A candidate must retain the same result contract: shape, solver settings
    carried by the record, input location, lifecycle, initialization policy,
    and state-reset policy.  The gate is intentionally conservative: it is
    useful only on a fixed runner and rejects short or noisy samples.

    ``allow_native_version_change`` leaves only the native extensions'
    ``abi_version`` and ``python_api_version`` out of the fingerprint
    comparison. It exists for the interleaved A/B runner, which measures both
    builds on the same host in alternating order; a gate against a stored
    baseline must keep the default and reject an interface change.

    ``iteration_policy="relative"`` is likewise for the interleaved runner
    only; see ``ITERATION_POLICIES``.
    """

    if iteration_policy not in ITERATION_POLICIES:
        raise ValueError(f"iteration_policy must be one of {ITERATION_POLICIES}")

    _validate_thresholds(
        cpu_max_slowdown=cpu_max_slowdown,
        gpu_max_slowdown=gpu_max_slowdown,
        min_repeats=min_repeats,
        cpu_max_relative_mad=cpu_max_relative_mad,
        gpu_max_relative_mad=gpu_max_relative_mad,
        max_iteration_delta=max_iteration_delta,
        max_competitor_slowdown=max_competitor_slowdown,
    )
    validate_record(baseline)
    validate_record(candidate)
    requested_engines = frozenset(engines)
    baseline_cases = _case_index(baseline)
    candidate_cases = _case_index(candidate)
    checks: list[RegressionCheck] = []

    for key, baseline_case in sorted(baseline_cases.items(), key=lambda item: repr(item[0])):
        if key.engine not in requested_engines:
            continue
        candidate_case = candidate_cases.get(key)
        max_slowdown = gpu_max_slowdown if key.engine in GPU_ENGINES else cpu_max_slowdown
        if candidate_case is None:
            checks.append(
                RegressionCheck(
                    key=key,
                    passed=False,
                    baseline_seconds=None,
                    candidate_seconds=None,
                    slowdown_ratio=None,
                    max_slowdown=max_slowdown,
                    competitor_engine=DIRECT_COMPETITORS.get(key.engine),
                    competitor_seconds=None,
                    competitor_ratio=None,
                    max_competitor_slowdown=(
                        max_competitor_slowdown if require_competitor_parity else None
                    ),
                    baseline_relative_mad=None,
                    candidate_relative_mad=None,
                    reasons=("candidate record is missing this benchmark case",),
                )
            )
            continue
        checks.append(
            _compare_case(
                baseline,
                candidate,
                key,
                baseline_case,
                candidate_case,
                candidate_cases=candidate_cases,
                max_slowdown=max_slowdown,
                min_repeats=min_repeats,
                max_relative_mad=(
                    gpu_max_relative_mad if key.engine in GPU_ENGINES else cpu_max_relative_mad
                ),
                max_iteration_delta=max_iteration_delta,
                require_competitor_parity=require_competitor_parity,
                max_competitor_slowdown=max_competitor_slowdown,
                require_same_hardware=require_same_hardware,
                allow_native_version_change=allow_native_version_change,
                iteration_policy=iteration_policy,
            )
        )
    return checks


def _compare_case(
    baseline_record: Mapping[str, Any],
    candidate_record: Mapping[str, Any],
    key: MeasurementKey,
    baseline_case: Mapping[str, Any],
    candidate_case: Mapping[str, Any],
    *,
    candidate_cases: Mapping[MeasurementKey, Mapping[str, Any]],
    max_slowdown: float,
    min_repeats: int,
    max_relative_mad: float,
    max_iteration_delta: int,
    require_competitor_parity: bool,
    max_competitor_slowdown: float,
    require_same_hardware: bool,
    allow_native_version_change: bool,
    iteration_policy: str = "absolute",
) -> RegressionCheck:
    baseline_seconds = _timings(baseline_case)
    candidate_seconds = _timings(candidate_case)
    baseline_median = median(baseline_seconds)
    candidate_median = median(candidate_seconds)
    baseline_mad = relative_mad(baseline_seconds)
    candidate_mad = relative_mad(candidate_seconds)
    reasons: list[str] = []
    include_native_versions = not allow_native_version_change
    if require_same_hardware and hardware_fingerprint(
        baseline_record, key.engine, include_native_versions=include_native_versions
    ) != hardware_fingerprint(
        candidate_record, key.engine, include_native_versions=include_native_versions
    ):
        reasons.append("hardware or runtime fingerprint differs")
    if len(baseline_seconds) < min_repeats:
        reasons.append(f"baseline has {len(baseline_seconds)} repeats; need at least {min_repeats}")
    if len(candidate_seconds) < min_repeats:
        reasons.append(
            f"candidate has {len(candidate_seconds)} repeats; need at least {min_repeats}"
        )
    if baseline_mad > max_relative_mad:
        reasons.append(f"baseline relative MAD {baseline_mad:.1%} exceeds {max_relative_mad:.1%}")
    if candidate_mad > max_relative_mad:
        reasons.append(f"candidate relative MAD {candidate_mad:.1%} exceeds {max_relative_mad:.1%}")
    baseline_result = _mapping(baseline_case, "result")
    candidate_result = _mapping(candidate_case, "result")
    if not _all_batches_converged(baseline_result):
        reasons.append("baseline did not converge for every batch")
    if not _all_batches_converged(candidate_result):
        reasons.append("candidate did not converge for every batch")
    baseline_iterations = _median_iterations(baseline_result)
    candidate_iterations = _median_iterations(candidate_result)
    slowdown = candidate_median / baseline_median
    if slowdown > max_slowdown:
        reasons.append(f"slowdown {slowdown:.3f} exceeds limit {max_slowdown:.3f}")
    per_iteration_ratio = (
        slowdown * baseline_iterations / candidate_iterations
        if baseline_iterations > 0 and candidate_iterations > 0
        else None
    )
    baseline_objective = _median_final_objective(baseline_result)
    candidate_objective = _median_final_objective(candidate_result)
    objective_difference = (
        abs(candidate_objective - baseline_objective) / max(abs(baseline_objective), 1e-300)
        if baseline_objective is not None and candidate_objective is not None
        else None
    )
    relative = iteration_policy == "relative" and key.dtype == "float32"
    iteration_delta = abs(candidate_iterations - baseline_iterations)
    iterations_changed = False
    if iteration_delta > max_iteration_delta:
        if not relative:
            reasons.append(
                "median solver iterations differ by "
                f"{iteration_delta:.0f}; allowed {max_iteration_delta}"
            )
        else:
            iterations_changed = True
            allowed = max(
                max_iteration_delta,
                FLOAT32_RELATIVE_ITERATION_FRACTION * baseline_iterations,
            )
            if iteration_delta > allowed:
                reasons.append(
                    f"median solver iterations differ by {iteration_delta:.0f}; the float32 "
                    f"relative policy allows {allowed:g}"
                )
            if per_iteration_ratio is None:
                reasons.append("per-iteration slowdown is undefined for zero iterations")
            elif per_iteration_ratio > 1.0:
                reasons.append(
                    f"per-iteration slowdown {per_iteration_ratio:.3f} exceeds limit 1.000"
                )
            if objective_difference is None:
                reasons.append(
                    "the float32 relative iteration policy needs median_final_objective "
                    "in both records"
                )
            elif objective_difference > FLOAT32_FINAL_OBJECTIVE_RTOL:
                reasons.append(
                    f"final objectives differ by {objective_difference:.2e} (relative); "
                    f"limit {FLOAT32_FINAL_OBJECTIVE_RTOL:.0e}"
                )
    competitor_engine = DIRECT_COMPETITORS.get(key.engine)
    competitor_seconds: float | None = None
    competitor_ratio: float | None = None
    if require_competitor_parity and competitor_engine is not None:
        competitor_case = candidate_cases.get(replace(key, engine=competitor_engine))
        if competitor_case is None:
            reasons.append(f"candidate lacks matched {competitor_engine} competitor case")
        else:
            competitor_seconds = median(_timings(competitor_case))
            competitor_ratio = candidate_median / competitor_seconds
            competitor_result = _mapping(competitor_case, "result")
            if not _all_batches_converged(competitor_result):
                reasons.append(f"matched {competitor_engine} competitor did not converge")
            if competitor_ratio > max_competitor_slowdown:
                reasons.append(
                    f"native/reference ratio {competitor_ratio:.3f} exceeds "
                    f"{max_competitor_slowdown:.3f} against {competitor_engine}"
                )
    return RegressionCheck(
        key=key,
        passed=not reasons,
        baseline_seconds=baseline_median,
        candidate_seconds=candidate_median,
        slowdown_ratio=slowdown,
        max_slowdown=max_slowdown,
        competitor_engine=competitor_engine,
        competitor_seconds=competitor_seconds,
        competitor_ratio=competitor_ratio,
        max_competitor_slowdown=(max_competitor_slowdown if require_competitor_parity else None),
        baseline_relative_mad=baseline_mad,
        candidate_relative_mad=candidate_mad,
        reasons=tuple(reasons),
        iteration_policy="float32_relative" if relative else "absolute",
        baseline_iterations=baseline_iterations,
        candidate_iterations=candidate_iterations,
        per_iteration_ratio=per_iteration_ratio,
        final_objective_relative_difference=objective_difference,
        iterations_changed=iterations_changed and not reasons,
    )


def _case_index(record: Mapping[str, Any]) -> dict[MeasurementKey, Mapping[str, Any]]:
    return {measurement_key(case): case for case in record["cases"]}


def _validate_thresholds(
    *,
    cpu_max_slowdown: float,
    gpu_max_slowdown: float,
    min_repeats: int,
    cpu_max_relative_mad: float,
    gpu_max_relative_mad: float,
    max_iteration_delta: int,
    max_competitor_slowdown: float,
) -> None:
    if (
        not isfinite(cpu_max_slowdown)
        or not isfinite(gpu_max_slowdown)
        or cpu_max_slowdown < 1
        or gpu_max_slowdown < 1
    ):
        raise ValueError("maximum slowdown must be at least 1.0")
    if min_repeats < 1:
        raise ValueError("min_repeats must be positive")
    if (
        not isfinite(cpu_max_relative_mad)
        or not isfinite(gpu_max_relative_mad)
        or not 0 <= cpu_max_relative_mad < 1
        or not 0 <= gpu_max_relative_mad < 1
    ):
        raise ValueError("maximum relative MAD must be in [0, 1)")
    if max_iteration_delta < 0:
        raise ValueError("max_iteration_delta must be non-negative")
    if not isfinite(max_competitor_slowdown) or max_competitor_slowdown <= 0:
        raise ValueError("max_competitor_slowdown must be positive")
