"""Merge and gate fixed-runner benchmark records captured in interleaved order."""

from __future__ import annotations

import copy
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any

try:
    from .performance_policy import (
        GPU_ENGINES,
        NATIVE_METADATA_SECTIONS,
        MeasurementKey,
        compare_records,
        measurement_key,
        native_versions,
        validate_record,
    )
except ImportError:  # pragma: no cover - direct script imports use the sibling directory.
    from performance_policy import (
        GPU_ENGINES,
        NATIVE_METADATA_SECTIONS,
        MeasurementKey,
        compare_records,
        measurement_key,
        native_versions,
        validate_record,
    )

#: Version 2 added ``allow_native_version_change`` and ``native_versions``: a
#: passing v2 gate may compare across a native ABI/API change, which a v1 gate
#: never could, so a reader must be able to tell the two apart. Version 3 adds
#: ``iteration_policy`` and ``iterations_changed``: under the float32 relative
#: policy a passing gate may contain float32 cases whose iteration counts
#: moved, which no earlier gate allowed.
GATE_SCHEMA_VERSION = 3


@dataclass(frozen=True, slots=True)
class PairedRegressionCheck:
    """Existing fixed-runner checks plus the median of paired A/B ratios."""

    key: MeasurementKey
    passed: bool
    paired_median_slowdown: float | None
    max_paired_slowdown: float
    pairs: int
    candidate_faster_pairs: int
    candidate_slower_pairs: int
    reasons: tuple[str, ...]
    fixed_runner: dict[str, Any]


def _index(record: dict[str, Any]) -> dict[MeasurementKey, dict[str, Any]]:
    return {measurement_key(case): case for case in record["cases"]}


def merge_round_records(
    records: list[dict[str, Any]],
    *,
    variant: str,
    pair_id: str,
    execution_order: list[int],
) -> dict[str, Any]:
    """Combine one-sample round records without losing their round pairing."""

    if not records:
        raise ValueError("at least one benchmark round is required")
    if len(records) != len(execution_order):
        raise ValueError("execution_order must have one entry per benchmark round")
    for record in records:
        validate_record(record)
        for case in record["cases"]:
            result = case["result"]
            if len(result["seconds"]) != 1 or "iterations" not in result:
                raise ValueError("each interleaved round requires one timing and iteration sample")
    merged = copy.deepcopy(records[0])
    reference_environment = records[0].get("environment")
    reference_arguments = records[0].get("arguments")
    reference_profile = records[0].get("profile")
    for record in records[1:]:
        if record.get("environment") != reference_environment:
            raise ValueError("hardware or runtime metadata changed between interleaved rounds")
        if (
            record.get("arguments") != reference_arguments
            or record.get("profile") != reference_profile
        ):
            raise ValueError("benchmark arguments changed between interleaved rounds")
    expected = set(_index(merged))
    if not expected:
        raise ValueError("benchmark rounds contain no measured cases")
    per_round = [_index(record) for record in records]
    for index in per_round[1:]:
        if set(index) != expected:
            raise ValueError("interleaved rounds do not contain identical benchmark cases")

    merged_index = _index(merged)
    for key in expected:
        results = [index[key]["result"] for index in per_round]
        sample_repetitions = {result.get("sample_repetitions") for result in results}
        if len(sample_repetitions) != 1:
            raise ValueError(
                "sample repetition calibration changed between interleaved rounds; "
                "rerun with --freeze-sample-repetitions"
            )
        seconds = [float(value) for result in results for value in result["seconds"]]
        iterations = [float(value) for result in results for value in result["iterations"]]
        if len(seconds) != len(records) or len(iterations) != len(records):
            raise ValueError("each interleaved round must contain exactly one statistical sample")
        result = merged_index[key]["result"]
        result["seconds"] = seconds
        result["iterations"] = iterations
        result["median_seconds"] = statistics.median(seconds)
        result["minimum_seconds"] = min(seconds)
        result["maximum_seconds"] = max(seconds)
        result["median_iterations"] = statistics.median(iterations)
        result["all_batches_converged"] = all(
            bool(round_result["all_batches_converged"]) for round_result in results
        )
        result["median_samples_per_second"] = key.samples / result["median_seconds"]
        # The final objective is carried only when every round recorded it;
        # a record from a harness that predates it simply omits the field.
        if all("final_objectives" in round_result for round_result in results):
            objectives = [
                float(value)
                for round_result in results
                for value in round_result["final_objectives"]
            ]
            result["final_objectives"] = objectives
            result["median_final_objective"] = statistics.median(objectives)
        else:
            result.pop("final_objectives", None)
            result.pop("median_final_objective", None)

    merged["arguments"]["repeats"] = len(records)
    merged["interleaved_capture"] = {
        "pair_id": pair_id,
        "variant": variant,
        "rounds": len(records),
        "round_indexes": list(range(len(records))),
        "execution_order": execution_order,
        "sample_alignment": "round_index",
    }
    return merged


def compare_interleaved_records(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    engines: frozenset[str],
    cpu_max_slowdown: float = 1.10,
    gpu_max_slowdown: float = 1.15,
    min_pairs: int = 9,
    cpu_max_relative_mad: float = 0.05,
    gpu_max_relative_mad: float = 0.10,
    max_iteration_delta: int = 1,
    max_competitor_slowdown: float = 1.0,
    allow_native_version_change: bool = False,
    iteration_policy: str = "absolute",
) -> list[PairedRegressionCheck]:
    """Require both the existing policy and an aligned paired slowdown gate.

    ``allow_native_version_change`` lets an A/B whose two builds report a
    different native ``abi_version``/``python_api_version`` be compared; every
    other hardware and runtime fingerprint field must still match.
    """

    baseline_capture = baseline.get("interleaved_capture")
    candidate_capture = candidate.get("interleaved_capture")
    if not isinstance(baseline_capture, dict) or not isinstance(candidate_capture, dict):
        raise ValueError("records must be produced by the interleaved capture runner")
    if baseline_capture.get("pair_id") != candidate_capture.get("pair_id"):
        raise ValueError("baseline and candidate interleaved pair IDs differ")
    if baseline_capture.get("round_indexes") != candidate_capture.get("round_indexes"):
        raise ValueError("baseline and candidate round indexes differ")
    if baseline_capture.get("sample_repetitions") != candidate_capture.get("sample_repetitions"):
        raise ValueError("baseline and candidate used different sample repetition policies")
    baseline_order = baseline_capture.get("execution_order")
    candidate_order = candidate_capture.get("execution_order")
    if not isinstance(baseline_order, list) or not isinstance(candidate_order, list):
        raise ValueError("interleaved records are missing execution order")
    for record, capture, variant in (
        (baseline, baseline_capture, "baseline"),
        (candidate, candidate_capture, "candidate"),
    ):
        rounds = len(capture["execution_order"])
        if (
            not capture.get("pair_id")
            or capture.get("variant") != variant
            or not rounds
            or capture.get("rounds") != rounds
            or capture.get("round_indexes") != list(range(rounds))
            or capture.get("sample_alignment") != "round_index"
            or any(type(position) is not int for position in capture["execution_order"])
        ):
            raise ValueError("invalid interleaved round metadata")
        validate_record(record)
        if any(len(case["result"]["seconds"]) != rounds for case in record["cases"]):
            raise ValueError("timing samples do not match interleaved rounds")
    if len(baseline_order) != len(candidate_order) or any(
        {baseline_position, candidate_position} != {0, 1}
        for baseline_position, candidate_position in zip(
            baseline_order, candidate_order, strict=True
        )
    ):
        raise ValueError("each round must contain one baseline and one candidate in opposite order")
    if any(current == previous for previous, current in zip(baseline_order, baseline_order[1:])):
        raise ValueError("baseline/candidate execution order must alternate between rounds")

    fixed_checks = compare_records(
        baseline,
        candidate,
        engines=engines,
        cpu_max_slowdown=cpu_max_slowdown,
        gpu_max_slowdown=gpu_max_slowdown,
        min_repeats=min_pairs,
        cpu_max_relative_mad=cpu_max_relative_mad,
        gpu_max_relative_mad=gpu_max_relative_mad,
        max_iteration_delta=max_iteration_delta,
        require_competitor_parity=True,
        max_competitor_slowdown=max_competitor_slowdown,
        require_same_hardware=True,
        allow_native_version_change=allow_native_version_change,
        iteration_policy=iteration_policy,
    )
    baseline_cases = _index(baseline)
    candidate_cases = _index(candidate)
    paired: list[PairedRegressionCheck] = []
    for fixed in fixed_checks:
        maximum = gpu_max_slowdown if fixed.key.engine in GPU_ENGINES else cpu_max_slowdown
        reasons = list(fixed.reasons)
        baseline_seconds = baseline_cases[fixed.key]["result"]["seconds"]
        match = candidate_cases.get(fixed.key)
        candidate_seconds = match["result"]["seconds"] if match is not None else []
        if match and match["result"].get("sample_repetitions", 1) != baseline_cases[fixed.key][
            "result"
        ].get("sample_repetitions", 1):
            reasons.append("paired samples used different repetition counts")
        if len(baseline_seconds) != len(candidate_seconds):
            reasons.append("baseline and candidate have different paired sample counts")
            ratios: list[float] = []
        else:
            ratios = [
                float(candidate_value) / float(baseline_value)
                for baseline_value, candidate_value in zip(
                    baseline_seconds, candidate_seconds, strict=True
                )
            ]
        if len(ratios) < min_pairs:
            reasons.append(f"paired capture has {len(ratios)} pairs; need at least {min_pairs}")
        paired_median = statistics.median(ratios) if ratios else None
        if paired_median is not None and (
            not math.isfinite(paired_median) or paired_median > maximum
        ):
            reasons.append(
                f"paired median slowdown {paired_median:.3f} exceeds limit {maximum:.3f}"
            )
        paired.append(
            PairedRegressionCheck(
                key=fixed.key,
                passed=not reasons,
                paired_median_slowdown=paired_median,
                max_paired_slowdown=maximum,
                pairs=len(ratios),
                candidate_faster_pairs=sum(ratio < 1.0 for ratio in ratios),
                candidate_slower_pairs=sum(ratio > 1.0 for ratio in ratios),
                reasons=tuple(reasons),
                fixed_runner={**asdict(fixed), "key": asdict(fixed.key)},
            )
        )
    return paired


def native_version_evidence(
    checks: list[PairedRegressionCheck],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Each side's native interface versions, per native family that was gated.

    Keyed by the ``environment`` section the versions were read from
    (``native_cpu`` or ``native_cuda_abi``), so the gate itself shows whether
    it compared, say, native CUDA ABI 1 against ABI 2.
    """

    evidence: dict[str, dict[str, Any]] = {}
    for engine in sorted({check.key.engine for check in checks}):
        section = NATIVE_METADATA_SECTIONS.get(engine)
        if section is None or section in evidence:
            continue
        baseline_versions = native_versions(baseline, engine)
        candidate_versions = native_versions(candidate, engine)
        evidence[section] = {
            "baseline": baseline_versions,
            "candidate": candidate_versions,
            "changed": baseline_versions != candidate_versions,
        }
    return evidence


def report(
    checks: list[PairedRegressionCheck],
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    allow_native_version_change: bool,
    iteration_policy: str = "absolute",
) -> dict[str, Any]:
    """Build ``gate.json``; the option and native versions are always recorded."""

    return {
        "schema": "renewable-huber-interleaved-regression-gate",
        "schema_version": GATE_SCHEMA_VERSION,
        "passed": bool(checks) and all(check.passed for check in checks),
        "checked_cases": len(checks),
        "allow_native_version_change": bool(allow_native_version_change),
        # Schema 3: which iteration rule float32 cases were held to, and every
        # case whose iteration count moved but was accepted under it.
        "iteration_policy": iteration_policy,
        "iterations_changed": [
            asdict(check.key)
            for check in checks
            if check.passed and check.fixed_runner.get("iterations_changed")
        ],
        "native_versions": native_version_evidence(checks, baseline, candidate),
        # How sample blocks were sized; absent for records merged by hand.
        "sample_repetitions": baseline.get("interleaved_capture", {}).get("sample_repetitions"),
        "checks": [{**asdict(check), "key": asdict(check.key)} for check in checks],
    }
