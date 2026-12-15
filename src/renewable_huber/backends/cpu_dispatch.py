"""Host-local runtime policy that lets ``backend="auto"`` use the Rust CPU engine.

``backend="auto"`` used to mean "NumPy on CPU, CuPy on CUDA" with no other
input.  That is safe but leaves the native CPU engine unused unless a caller
already knows it wins, and whether it wins is a property of *this* host: the
same shape is 1.17x-15.65x faster than NumPy on the fixed Ryzen runner and
slower than NumPy on the WSL2 development host, because the two have different
core counts and different linked BLAS builds.

The design constraints this module answers are therefore:

* **No CPU identity.**  Brand strings, model numbers and micro-architecture
  names are never read.  They do not predict BLAS quality, thread count or
  memory bandwidth, and a lookup table keyed on them silently mispredicts on
  every processor nobody measured.
* **Nothing persisted.**  A calibration written to disk becomes wrong the
  moment the file is copied to another machine, or the moment NumPy is
  relinked.  The cache lives in the process and dies with it -- and does not
  even survive a ``fork``, because a worker child is often pinned to a
  different set of cores than the parent that measured.
* **Valid only for the context it was taken in.**  The cache key carries a
  :class:`RuntimeSignature`: the affinity mask itself where the platform
  reports one, the usable CPU count, and the thread-pool environment.  Re-pin
  the process -- even to a different set of the *same size* -- or change
  ``OMP_NUM_THREADS``, and the stale measurement is discarded rather than
  reused.  None of those inputs names a processor.
* **Generalisation, not a shape map.**  Probes measure a handful of shapes;
  the decision is made for shapes nobody measured.  What is fitted is the
  *ratio* ``native / NumPy`` as a smooth function of normalised log work
  features, together with the uncertainty of that prediction, so extrapolating
  further from the probes automatically demands a larger measured win.
* **Bounded cost.**  A one-shot ``fit`` must never pay for a second full solve
  of the caller's data.  The hard bound is the ladder: a fixed set of small
  probe shapes run a fixed number of times, so the work is known before
  anything is measured and no clock can change it.  A soft probe-start
  deadline stops the ladder early on a slow host, and the whole thing only
  runs once the caller's own batch is large enough to amortise it.  See
  ``docs/cpu-auto-dispatch-rfc.md`` for the arithmetic.
* **Fail to NumPy.**  Every failure mode -- extension missing, engine refusing
  to build, probe raising, clock too coarse, degenerate fit, budget exhausted
  -- resolves to the portable NumPy backend and is recorded, never raised.

Explicit ``backend="numpy"`` and ``backend="native_cpu"`` do not consult any of
this, and ``device="cuda"`` never reaches it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from time import perf_counter
from typing import Any

from ._cpu_calibration import CpuDispatchCache, NativeCpuProbeRunner, ProbeRunner
from ._cpu_model import (
    DEFAULT_POLICY,
    ENGINES,
    NATIVE_CPU,
    NUMPY,
    CalibrationKey,
    CalibrationOutcome,
    CpuDispatchDecision,
    DispatchPolicy,
    Probe,
    ProbeMeasurement,
    RatioModel,
    RuntimeSignature,
    _fit_ratio_model,
)
from ._cpu_model import PROBE_LADDER as PROBE_LADDER

try:  # Optional: installed transitively by scikit-learn, absent in NumPy-only installs.
    from threadpoolctl import threadpool_info as _threadpool_info
except ImportError:  # pragma: no cover - availability differs by installation extra
    _threadpool_info = None

__all__ = [
    "CalibrationKey",
    "CalibrationOutcome",
    "CpuDispatchCache",
    "CpuDispatchDecision",
    "DispatchPolicy",
    "Probe",
    "ProbeMeasurement",
    "ProbeRunner",
    "RatioModel",
    "RuntimeSignature",
    "auto_cpu_dispatch_applies",
    "current_runtime_signature",
    "reset_cpu_dispatch_cache",
    "select_cpu_backend",
]


#: Variables every mainstream BLAS, OpenMP and Rayon build reads to size its
#: pool.  Their *values* are part of the execution context a measurement was
#: taken in; none of them names a processor.
THREAD_ENVIRONMENT_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def _cpu_context() -> tuple[tuple[int, ...] | None, int | None, str]:
    """Return ``(affinity mask, count, source)`` for this process, portably.

    ``sched_getaffinity`` is the only one of these that notices a ``taskset``
    or a cgroup, and it is the only one that reports *which* CPUs rather than
    how many, so it is preferred where it exists.  It is absent on macOS and
    Windows and can raise under a restrictive sandbox; ``cpu_count`` may return
    ``None`` anywhere.  Each degradation is named rather than guessed at, so a
    caller reading the record can tell "one core" from "could not look".
    """

    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            mask = tuple(sorted(affinity(0)))
        except OSError:
            pass
        else:
            return mask, len(mask), "sched_getaffinity"
    count = os.cpu_count()
    if count is not None:
        return None, count, "cpu_count"
    return None, None, "unavailable"


def _threadpool_context() -> tuple[tuple[tuple[str, str, str, int | None], ...], str]:
    """Return effective loaded BLAS/OpenMP pool sizes without requiring the helper.

    scikit-learn and joblib can change these pools through ``threadpoolctl``
    without changing any environment variable.  When the optional helper is
    unavailable, affinity and environment inputs still provide the portable
    baseline signature; an introspection failure must never break ``fit``.
    """

    if _threadpool_info is None:
        return (), "unavailable"
    try:
        pools = _threadpool_info()
    except Exception:
        return (), "error"

    snapshot: list[tuple[str, str, str, int | None]] = []
    for pool in pools:
        if not isinstance(pool, dict):
            continue
        threads = pool.get("num_threads")
        if isinstance(threads, bool) or not isinstance(threads, int):
            threads = None
        user_api = pool.get("user_api")
        internal_api = pool.get("internal_api")
        prefix = pool.get("prefix")
        snapshot.append(
            (
                user_api if isinstance(user_api, str) else "",
                internal_api if isinstance(internal_api, str) else "",
                prefix if isinstance(prefix, str) else "",
                threads,
            )
        )
    return tuple(sorted(snapshot)), "threadpoolctl"


def current_runtime_signature() -> RuntimeSignature:
    """Sample the execution context this process is running in right now."""

    mask, usable, source = _cpu_context()
    threadpools, threadpool_source = _threadpool_context()
    return RuntimeSignature(
        affinity=mask,
        usable_cpus=usable,
        thread_environment=tuple(
            (name, os.environ[name]) for name in THREAD_ENVIRONMENT_KEYS if name in os.environ
        ),
        threadpools=threadpools,
        threadpool_source=threadpool_source,
        source=source,
    )


_CACHE = CpuDispatchCache()

if hasattr(os, "register_at_fork"):  # pragma: no branch - POSIX only
    os.register_at_fork(after_in_child=_CACHE.invalidate_after_fork)


def reset_cpu_dispatch_cache() -> None:
    """Discard every cached calibration.  Intended for tests and benchmarks."""

    _CACHE.clear()


def auto_cpu_dispatch_applies(backend: str, device: str) -> bool:
    """Whether the workload-aware CPU policy governs this configuration.

    Only ``backend="auto"`` off the CUDA device.  An explicit backend name is
    an instruction, not a hint, and ``device="cuda"`` is resolved by
    :func:`~renewable_huber.backends.resolve_backend` exactly as before.
    """

    return backend == "auto" and device != "cuda"


def select_cpu_backend(
    *,
    samples: int,
    parameters: int,
    dtype: str,
    penalty: str,
    n_threads: int | None = None,
    policy: DispatchPolicy = DEFAULT_POLICY,
    cache: CpuDispatchCache | None = None,
    runner: ProbeRunner | None = None,
    clock: Callable[[], float] = perf_counter,
) -> CpuDispatchDecision:
    """Choose between NumPy and the native CPU engine for one batch shape.

    ``parameters`` is the design width the solver will actually see, so the
    intercept column is already included by the caller.

    A pure function of the batch shape, the policy, and whatever measurement
    the cache holds for the current execution context.  Calling it twice with
    the same arguments gives the same answer, and no caller's decision changes
    another caller's.
    """

    store = _CACHE if cache is None else cache
    work_units = float(samples) * float(parameters) ** 2
    if work_units < policy.minimum_work_units:
        return CpuDispatchDecision(
            backend=NUMPY,
            reason=(
                f"batch work {work_units:.3g} is below the {policy.minimum_work_units:.3g} "
                "dispatch threshold; NumPy is used without calibrating"
            ),
            work_units=work_units,
            calibrated=False,
        )

    # The common first small fit cannot reuse evidence that does not exist.
    # Return before optional thread-pool introspection so sklearn's richer
    # execution-context signature does not add latency to an uncalibrated
    # workload that is too small to measure anyway. A concurrent calibration
    # completing just after this check only makes this one call conservative.
    if work_units < policy.calibration_work_units and store.is_empty():
        return CpuDispatchDecision(
            backend=NUMPY,
            reason=(
                f"batch work {work_units:.3g} is below the "
                f"{policy.calibration_work_units:.3g} calibration threshold and this "
                "process has no host model yet; NumPy is used without measuring"
            ),
            work_units=work_units,
            calibrated=False,
        )

    signature = current_runtime_signature()
    key = CalibrationKey(dtype=dtype, penalty=penalty, n_threads=n_threads, signature=signature)
    # Anything measured under a different affinity or thread environment is not
    # merely a cache miss, it is wrong; drop it rather than leave it to rot.
    store.discard_other_signatures(signature)
    outcome = store.peek(key)
    if outcome is None:
        if work_units < policy.calibration_work_units:
            return CpuDispatchDecision(
                backend=NUMPY,
                reason=(
                    f"batch work {work_units:.3g} is below the "
                    f"{policy.calibration_work_units:.3g} calibration threshold and this "
                    "process has no host model yet; NumPy is used without measuring"
                ),
                work_units=work_units,
                calibrated=False,
            )
        outcome = store.outcome(
            key,
            lambda: _calibrate(
                key,
                policy=policy,
                runner=NativeCpuProbeRunner(policy) if runner is None else runner,
                clock=clock,
            ),
        )
    if outcome.model is None:
        return CpuDispatchDecision(
            backend=NUMPY,
            reason=outcome.reason,
            work_units=work_units,
            calibrated=False,
            calibration_seconds=outcome.elapsed_seconds,
            probe_count=len(outcome.measurements),
        )

    model = outcome.model
    distance = model.log_extrapolation(samples, parameters)
    if distance > policy.maximum_log_extrapolation:
        return CpuDispatchDecision(
            backend=NUMPY,
            reason=(
                f"shape {samples}x{parameters} is {math.exp(distance):.3g}x outside the "
                "calibrated range; the host model is not extrapolated that far"
            ),
            work_units=work_units,
            calibrated=True,
            calibration_seconds=outcome.elapsed_seconds,
            probe_count=model.probe_count,
        )

    mean, error = model.predict(samples, parameters)
    upper = mean + policy.uncertainty_multiplier * error
    threshold = math.log1p(-policy.enter_margin)
    native = upper < threshold

    outcome_phrase = (
        "clearing the entry margin"
        if native
        else f"short of the {math.exp(threshold):.3f} threshold; NumPy is retained"
    )
    reason = (
        f"calibrated host model predicts native/NumPy {math.exp(mean):.3f} "
        f"(conservative upper bound {math.exp(upper):.3f}) at {samples}x{parameters} "
        f"on {signature.describe()}, {outcome_phrase}"
    )
    return CpuDispatchDecision(
        backend=NATIVE_CPU if native else NUMPY,
        reason=reason,
        work_units=work_units,
        calibrated=True,
        predicted_ratio=math.exp(mean),
        ratio_upper_bound=math.exp(upper),
        calibration_seconds=outcome.elapsed_seconds,
        probe_count=model.probe_count,
    )


def _calibrate(
    key: CalibrationKey,
    *,
    policy: DispatchPolicy,
    runner: ProbeRunner,
    clock: Callable[[], float],
) -> CalibrationOutcome:
    """Run the probe ladder once and fit the host ratio model.

    Never raises.  Every path out of here is a :class:`CalibrationOutcome` the
    caller can act on, because a failure to measure must degrade to NumPy
    rather than break a ``fit`` the user did not ask to be optimised.
    """

    started = clock()

    def finished(status: str, reason: str, **extra: Any) -> CalibrationOutcome:
        return CalibrationOutcome(
            status=status,
            reason=reason,
            elapsed_seconds=max(0.0, clock() - started),
            **extra,
        )

    try:
        unavailable = runner.prepare(key)
    except Exception as error:
        return finished("failed", f"probe setup raised {type(error).__name__}: {error}")
    if unavailable is not None:
        return finished("unavailable", unavailable)

    # Soft: checked only between probes, so a probe that has started always
    # runs to completion. The hard bound on what this costs is the ladder.
    deadline = started + policy.probe_start_deadline_seconds
    measurements: list[ProbeMeasurement] = []
    for probe in policy.ordered_probes():
        if clock() >= deadline:
            break
        try:
            runner.prepare_probe(probe)
            timings = _time_probe_pair(runner, probe, policy=policy, clock=clock)
        except Exception as error:
            return finished(
                "failed",
                f"probe {probe.samples}x{probe.parameters} raised {type(error).__name__}: {error}",
                measurements=tuple(measurements),
            )
        if any(seconds <= 0.0 for seconds in timings.values()):
            # A clock too coarse to resolve this probe cannot support a ratio.
            # Larger probes may still resolve, so keep going.
            continue
        measurements.append(
            ProbeMeasurement(
                samples=probe.samples,
                parameters=probe.parameters,
                numpy_seconds=timings[NUMPY],
                native_seconds=timings[NATIVE_CPU],
            )
        )

    if len(measurements) < policy.minimum_probes:
        return finished(
            "insufficient",
            f"only {len(measurements)} of {len(policy.probe_ladder)} probes produced usable "
            f"timings before the {policy.probe_start_deadline_seconds:.3g}s probe-start "
            "deadline; NumPy is retained",
            measurements=tuple(measurements),
        )

    model = _fit_ratio_model(measurements, policy=policy)
    if model is None:
        return finished(
            "insufficient",
            "the probe timings do not identify a host cost model; NumPy is retained",
            measurements=tuple(measurements),
        )
    return finished(
        "calibrated",
        f"calibrated {len(measurements)} probes on this host",
        model=model,
        measurements=tuple(measurements),
    )


def engine_order(round_index: int) -> tuple[str, ...]:
    """Return the engine order for one round, alternating who goes first.

    Exported because the property it encodes is the point: with a fixed order,
    whichever engine runs first on a probe pays for the first touch of that
    probe's arrays and the first spin-up of its thread pool, and the other one
    is measured on a warm machine.  Always running NumPy first therefore biases
    every ratio in native's favour -- systematically, on every probe, in the
    one direction the policy is supposed to be conservative about.
    """

    return ENGINES if round_index % 2 == 0 else tuple(reversed(ENGINES))


def _time_probe_pair(
    runner: ProbeRunner,
    probe: Probe,
    *,
    policy: DispatchPolicy,
    clock: Callable[[], float],
) -> dict[str, float]:
    """Time both engines on one probe as an interleaved paired comparison.

    Each round runs both engines back to back and the rounds alternate which
    goes first, so over ``probe_repeats`` rounds each engine holds each
    position the same number of times and the first-touch cost cancels instead
    of landing on one side.  The per-engine minimum is then the right summary
    for a timing whose noise is one-sided: interference can only make a run
    slower than the machine is capable of.
    """

    best = {engine: math.inf for engine in ENGINES}
    round_index = 0
    for _ in range(policy.probe_warmups):
        for engine in engine_order(round_index):
            runner.run(engine, probe)
        round_index += 1
    for _ in range(policy.probe_repeats):
        for engine in engine_order(round_index):
            started = clock()
            runner.run(engine, probe)
            best[engine] = min(best[engine], clock() - started)
        round_index += 1
    return {
        engine: (0.0 if not math.isfinite(seconds) else seconds) for engine, seconds in best.items()
    }
