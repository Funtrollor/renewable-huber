"""Pure CPU dispatch inputs, bounded probe ladder and log-ratio regression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

#: The two engines compared.  Both consume and produce host NumPy arrays, which
#: is what makes swapping between them mid-decision free of any conversion.
NUMPY: Final = "numpy"
NATIVE_CPU: Final = "native_cpu"
ENGINES: tuple[str, str] = (NUMPY, NATIVE_CPU)


@dataclass(frozen=True, slots=True)
class Probe:
    """One calibration shape, expressed the way the estimator sees a batch."""

    samples: int
    features: int

    @property
    def parameters(self) -> int:
        """Design width.  Probes always carry an intercept column."""

        return self.features + 1

    @property
    def work_units(self) -> float:
        """Normalised work of one solver iteration.

        ``samples * parameters ** 2`` is the weighted Gram accumulation, which
        dominates every other term in the update for any shape this policy is
        allowed to consider.  It is a pure count, so it is comparable between
        hosts, dtypes and engines -- which is exactly what a budget argument
        needs.
        """

        return float(self.samples) * float(self.parameters) ** 2


#: Two levels per axis plus a geometric centre point.  A 2x2 factorial design
#: with a centre run is the smallest layout that identifies both slopes, keeps
#: the normal matrix well conditioned, and leaves residual degrees of freedom
#: for an honest noise estimate.  Ordered by work so that exhausting the budget
#: still leaves a design that spans both axes.
PROBE_LADDER: tuple[Probe, ...] = (
    Probe(samples=1_024, features=6),
    Probe(samples=8_192, features=6),
    Probe(samples=2_896, features=14),
    Probe(samples=1_024, features=32),
    Probe(samples=8_192, features=32),
)


@dataclass(frozen=True, slots=True)
class DispatchPolicy:
    """Every tunable in one reviewable place.

    Tests build their own instance rather than monkeypatching constants, so a
    threshold can be exercised without depending on the shipped value.
    """

    #: Floor for *using* a host model, in single-iteration work units.  Set at
    #: the bottom of the calibrated range -- the smallest probe -- so the model
    #: is never asked about a batch smaller than anything it measured, and so a
    #: batch too small to notice an engine swap never churns one.
    minimum_work_units: float = 5.0e4
    #: Floor for *paying* for a host model.  Acquiring evidence costs a ladder
    #: (:meth:`ladder_work_units`); using evidence already in the cache costs
    #: three dot products.  Only the first needs a batch large enough to
    #: amortise it, which is why the two thresholds are separate and why a
    #: process that has already calibrated dispatches far smaller batches.
    calibration_work_units: float = 1.5e8
    #: Fraction by which native must be predicted to beat NumPy.  *Every*
    #: native selection clears this independently: there is no sticky state, so
    #: two estimators asking about the same shape get the same answer whatever
    #: order they ran in, and one estimator's choice never lowers the bar for
    #: the next.
    enter_margin: float = 0.15
    #: Multiplier applied to the prediction standard error before comparing
    #: against the margin.  This is a deliberately blunt conservative
    #: allowance, **not** a calibrated confidence level: three coefficients are
    #: fitted from five probes, so two residual degrees of freedom remain, and
    #: no honest 95% claim can be read off a normal quantile at that size.  The
    #: residual-scale floor below dominates the arithmetic in practice.
    uncertainty_multiplier: float = 2.0
    #: Floor on the fitted residual scale, in log units.  Five probes can agree
    #: by luck; without a floor that would be read as certainty.  0.05 ~ 5%.
    minimum_log_residual_scale: float = 0.05
    #: Soft deadline for *starting* another probe, checked between probes.  A
    #: probe already running is never interrupted, so a calibration may finish
    #: after this instant; the hard bound on cost is the fixed ladder itself
    #: (:meth:`ladder_work_units`), which is what makes the budget argument in
    #: the RFC a statement about work rather than about a stopwatch.
    probe_start_deadline_seconds: float = 0.25
    probe_warmups: int = 1
    #: Timed rounds per probe.  Each round runs both engines, alternating which
    #: goes first, so neither engine is systematically measured on colder pages
    #: than the other.  Two is the smallest count that gives each engine one
    #: first position and one second position.
    probe_repeats: int = 2
    #: Probes pin the iteration count so both engines do identical work and so
    #: one probe cannot run away.  A real batch usually runs more iterations,
    #: over which native amortises its call overhead better than NumPy does, so
    #: a short probe understates native -- an error in the safe direction.
    probe_max_iter: int = 3
    #: The native engine rejects a non-positive tolerance; this is small enough
    #: that both engines run the full ``probe_max_iter``.
    probe_tol: float = 1e-12
    probe_ladder: tuple[Probe, ...] = PROBE_LADDER
    #: Three coefficients are fitted, so four probes is the smallest design
    #: with any residual degrees of freedom left.
    minimum_probes: int = 4
    #: Sanity rail on absurd inputs.  The leverage term already inflates the
    #: uncertainty smoothly with distance; this only refuses the ridiculous.
    maximum_log_extrapolation: float = math.log(1024.0)
    #: Probe datasets are generated from this seed, so a calibration depends on
    #: the host and nothing else.
    seed: int = 20_260_809

    def ordered_probes(self) -> tuple[Probe, ...]:
        """Return the ladder cheapest-first, so an early stop keeps the span."""

        return tuple(sorted(self.probe_ladder, key=lambda probe: probe.work_units))

    def ladder_work_units(self) -> float:
        """Total normalised work one full calibration spends.

        Counts every engine, every repetition, every warmup and the pinned
        iteration count, so it can be compared directly against a batch's own
        work.  **This is the hard bound on calibration cost**: it is fixed by
        the policy, independent of any clock, and cannot be exceeded however
        slow the host is.  The soft deadline only decides how much of it gets
        spent.  Used by the RFC and the benchmark tooling; nothing in the
        decision path depends on it.
        """

        per_call = sum(probe.work_units for probe in self.probe_ladder)
        calls = self.probe_warmups + self.probe_repeats
        return per_call * calls * len(ENGINES) * self.probe_max_iter


DEFAULT_POLICY = DispatchPolicy()


@dataclass(frozen=True, slots=True)
class RuntimeSignature:
    """How much machine this process can currently use.

    A measurement is only valid while the execution context that produced it
    holds.  Pin the process to two cores, or set ``OMP_NUM_THREADS=1`` between
    fits, and the ratio between a threaded native engine and a threaded BLAS
    moves -- without anything about the *host* changing.  Folding this into the
    cache key means such a change misses the cache and re-measures instead of
    answering from a calibration that no longer describes the machine.

    Everything here is a CPU number, a count, or a string the caller set.
    Nothing identifies the processor, and nothing is written anywhere.

    Deliberately *not* here: the native extension's own pool size. It is not an
    independent input -- the requested pool is already ``CalibrationKey``'s
    ``n_threads`` and the pool it actually gets is governed by the affinity
    mask and ``RAYON_NUM_THREADS`` recorded below -- and reading it makes the
    signature change for a reason that has nothing to do with the machine: it
    is unknown until something imports the extension, and calibrating is what
    imports it, so the very first calibration would invalidate itself and be
    paid twice.
    """

    #: Which CPUs, not how many. Two four-core pinnings on different cores are
    #: different machines from a memory-locality and cache-sharing point of
    #: view, so a length alone would let one be answered from the other's
    #: measurement.
    affinity: tuple[int, ...] | None
    usable_cpus: int | None
    thread_environment: tuple[tuple[str, str], ...]
    #: Effective BLAS/OpenMP pools when optional ``threadpoolctl`` is present.
    #: Paths and architecture strings are deliberately excluded.
    threadpools: tuple[tuple[str, str, str, int | None], ...]
    threadpool_source: str
    #: How the CPU set was obtained, so an unavailable probe is visible in the
    #: record rather than indistinguishable from a one-core machine.
    source: str

    def describe(self) -> str:
        return (
            f"{self.usable_cpus if self.usable_cpus is not None else 'unknown'} usable CPUs "
            f"via {self.source}"
        )


@dataclass(frozen=True, slots=True)
class CalibrationKey:
    """What a calibration is valid for.

    Not in the key: sample count and feature count, because generalising over
    those is the entire point; and anything naming the processor, because this
    process is already running on it and a brand string predicts nothing.
    """

    dtype: str
    penalty: str
    n_threads: int | None
    signature: RuntimeSignature


@dataclass(frozen=True, slots=True)
class ProbeMeasurement:
    """One probe shape timed on both engines."""

    samples: int
    parameters: int
    numpy_seconds: float
    native_seconds: float

    @property
    def ratio(self) -> float:
        return self.native_seconds / self.numpy_seconds


@dataclass(frozen=True, slots=True)
class RatioModel:
    """``log(native / NumPy)`` as a linear function of normalised log shape.

    Features are ``log(samples)`` and ``log(parameters)``, both centred on the
    probe design.  Centring is what keeps the normal matrix well conditioned
    and makes the leverage term read as "distance from what was measured".
    """

    coefficients: tuple[float, float, float]
    centre: tuple[float, float]
    inverse_gram: tuple[tuple[float, float, float], ...]
    residual_scale: float
    probe_count: int
    log_samples_span: tuple[float, float]
    log_parameters_span: tuple[float, float]

    def _row(self, samples: int, parameters: int) -> np.ndarray:
        return np.array(
            [
                1.0,
                math.log(samples) - self.centre[0],
                math.log(parameters) - self.centre[1],
            ],
            dtype=float,
        )

    def predict(self, samples: int, parameters: int) -> tuple[float, float]:
        """Return the predicted ``log`` ratio and its prediction standard error.

        The ``1 +`` inside the square root is what makes this a prediction
        interval rather than a confidence interval on the mean: a single future
        measurement carries its own noise on top of the fitted line.
        """

        row = self._row(samples, parameters)
        mean = float(row @ np.asarray(self.coefficients, dtype=float))
        leverage = float(row @ np.asarray(self.inverse_gram, dtype=float) @ row)
        error = self.residual_scale * math.sqrt(1.0 + max(leverage, 0.0))
        return mean, error

    def log_extrapolation(self, samples: int, parameters: int) -> float:
        """Return how far outside the measured box the shape sits, in log units."""

        distances = (
            self.log_samples_span[0] - math.log(samples),
            math.log(samples) - self.log_samples_span[1],
            self.log_parameters_span[0] - math.log(parameters),
            math.log(parameters) - self.log_parameters_span[1],
        )
        return max(0.0, *distances)


@dataclass(frozen=True, slots=True)
class CalibrationOutcome:
    """The result of trying to calibrate one key, successful or not.

    Immutable on purpose.  An earlier revision carried a mutable
    ``sticky_native`` flag so a key that had already chosen native could keep
    it under a looser threshold.  That made the answer depend on which
    estimator in the process asked first, which is not a property any caller
    can see or control; every native choice now clears the entry margin on its
    own evidence.
    """

    status: str
    reason: str
    model: RatioModel | None = None
    measurements: tuple[ProbeMeasurement, ...] = ()
    elapsed_seconds: float = 0.0

    @property
    def calibrated(self) -> bool:
        return self.model is not None


@dataclass(frozen=True, slots=True)
class CpuDispatchDecision:
    """A backend choice plus the evidence that produced it."""

    backend: str
    reason: str
    work_units: float
    calibrated: bool
    predicted_ratio: float | None = None
    ratio_upper_bound: float | None = None
    calibration_seconds: float = 0.0
    probe_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record for ``auto_dispatch_``."""

        return {
            "backend": self.backend,
            "reason": self.reason,
            "work_units": self.work_units,
            "calibrated": self.calibrated,
            "predicted_ratio": self.predicted_ratio,
            "ratio_upper_bound": self.ratio_upper_bound,
            "calibration_seconds": self.calibration_seconds,
            "probe_count": self.probe_count,
        }


def _triple(values: Any) -> tuple[float, float, float]:
    """Return a length-3 NumPy vector as a tuple of Python floats."""

    return (float(values[0]), float(values[1]), float(values[2]))


def _fit_ratio_model(
    measurements: Sequence[ProbeMeasurement],
    *,
    policy: DispatchPolicy,
) -> RatioModel | None:
    """Fit ``log(native/NumPy) ~ 1 + log(samples) + log(parameters)``.

    Returns ``None`` when the design is rank deficient or the numbers are not
    finite, which is a refusal to dispatch rather than an error.
    """

    log_samples = np.array([math.log(item.samples) for item in measurements], dtype=float)
    log_parameters = np.array([math.log(item.parameters) for item in measurements], dtype=float)
    log_ratio = np.array([math.log(item.ratio) for item in measurements], dtype=float)
    if not np.isfinite(log_ratio).all():
        return None

    centre = (float(log_samples.mean()), float(log_parameters.mean()))
    design = np.column_stack(
        (
            np.ones(len(measurements)),
            log_samples - centre[0],
            log_parameters - centre[1],
        )
    )
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    try:
        coefficients, _, _, _ = np.linalg.lstsq(design, log_ratio, rcond=None)
        inverse_gram = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    if not (np.isfinite(coefficients).all() and np.isfinite(inverse_gram).all()):
        return None

    residuals = design @ coefficients - log_ratio
    degrees_of_freedom = len(measurements) - design.shape[1]
    scale = (
        math.sqrt(float(residuals @ residuals) / degrees_of_freedom)
        if degrees_of_freedom > 0
        else 0.0
    )
    return RatioModel(
        # The design has exactly three columns (intercept, log samples, log
        # parameters), so both are indexed out explicitly to carry that length
        # into the declared fixed-size tuple types.
        coefficients=_triple(coefficients),
        centre=centre,
        inverse_gram=tuple(_triple(row) for row in inverse_gram),
        residual_scale=max(scale, policy.minimum_log_residual_scale),
        probe_count=len(measurements),
        log_samples_span=(float(log_samples.min()), float(log_samples.max())),
        log_parameters_span=(float(log_parameters.min()), float(log_parameters.max())),
    )
