"""Process-local calibration cache and concrete paired CPU workload."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from ._cpu_model import (
    DEFAULT_POLICY,
    NATIVE_CPU,
    NUMPY,
    CalibrationKey,
    CalibrationOutcome,
    DispatchPolicy,
    Probe,
    RuntimeSignature,
)


class ProbeRunner(Protocol):
    """What the calibrator needs from whatever actually executes a probe.

    Splitting *doing* from *timing* is what makes the policy testable: the
    suite supplies a runner that performs no work and a clock that advances by
    a scripted amount, and gets a fully deterministic simulated host.
    """

    def prepare(self, key: CalibrationKey) -> str | None:
        """Build both engines.  Return why native is unusable, or ``None``."""

    def prepare_probe(self, probe: Probe) -> None:
        """Materialise the probe's data outside any timed region."""

    def run(self, engine: str, probe: Probe) -> None:
        """Execute one update of ``probe`` on ``engine``."""


class NativeCpuProbeRunner:
    """Times real ``renewable_update`` calls for the two host CPU engines.

    Backends and datasets are built in :meth:`prepare` and :meth:`prepare_probe`
    so the region the calibrator times contains one update call and nothing
    else.  Each probe gets its own native backend: a resident engine is sized
    for one design width and cannot be handed a batch of another, which is also
    exactly how one estimator uses one engine for one stream.  The engine
    allocates its workspaces on its first call, which the untimed warmup
    absorbs.
    """

    def __init__(self, policy: DispatchPolicy = DEFAULT_POLICY) -> None:
        self._policy = policy
        self._key: CalibrationKey | None = None
        self._numpy_backend: Any = None
        self._native_backends: dict[Probe, Any] = {}
        self._config: Any = None
        self._data: dict[Probe, tuple[np.ndarray, np.ndarray]] = {}

    def prepare(self, key: CalibrationKey) -> str | None:
        from ..config import EstimatorConfig

        self._key = key
        self._config = EstimatorConfig(
            penalty=key.penalty,  # type: ignore[arg-type]
            dtype=key.dtype,  # type: ignore[arg-type]
            max_iter=self._policy.probe_max_iter,
            tol=self._policy.probe_tol,
            backend=NATIVE_CPU,
            n_jobs=key.n_threads,
        )
        self._numpy_backend = self._resolve(NUMPY)
        try:
            self._resolve(NATIVE_CPU)
        except Exception as error:  # BackendUnavailableError and anything under it
            return f"the native CPU engine is unusable on this host: {error}"
        return None

    def _resolve(self, engine: str) -> Any:
        from . import resolve_backend

        assert self._key is not None
        if engine == NUMPY:
            return resolve_backend(NUMPY, dtype=self._key.dtype)
        return resolve_backend(NATIVE_CPU, dtype=self._key.dtype, n_jobs=self._key.n_threads)

    def prepare_probe(self, probe: Probe) -> None:
        if probe in self._data:
            return
        self._native_backends[probe] = self._resolve(NATIVE_CPU)
        dtype = np.dtype(self._numpy_backend.dtype)
        rng = np.random.default_rng(self._policy.seed + probe.samples * 31 + probe.features)
        features = rng.standard_normal((probe.samples, probe.features), dtype=np.float64)
        coefficients = rng.standard_normal(probe.features)
        target = features @ coefficients + rng.standard_normal(probe.samples) * 0.25
        design = np.ascontiguousarray(
            np.column_stack((features, np.ones(probe.samples))), dtype=dtype
        )
        self._data[probe] = (design, np.ascontiguousarray(target, dtype=dtype))

    def run(self, engine: str, probe: Probe) -> None:
        from ..core import renewable_update
        from ..state import RenewableHuberState

        backend = self._numpy_backend if engine == NUMPY else self._native_backends[probe]
        design, target = self._data[probe]
        state = RenewableHuberState.empty(
            probe.features,
            fit_intercept=True,
            xp=backend.xp,
            dtype=backend.dtype,
        )
        renewable_update(
            design,
            target,
            state,
            self._config,
            backend,
            batch_weight=float(probe.samples),
        )


class CpuDispatchCache:
    """Process-local, thread-safe store of one calibration per key.

    Two callers racing on the same key must not both pay for a ladder, so a
    per-key lock serialises them and the loser sees the winner's result.
    Different keys still calibrate concurrently.  Nothing here is written to
    disk, so nothing here can outlive the process that measured it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[CalibrationKey, CalibrationOutcome] = {}
        self._key_locks: dict[CalibrationKey, threading.Lock] = {}

    def outcome(
        self,
        key: CalibrationKey,
        calibrate: Callable[[], CalibrationOutcome],
    ) -> CalibrationOutcome:
        """Return the cached outcome, calibrating exactly once if absent."""

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                return cached
            key_lock = self._key_locks.setdefault(key, threading.Lock())

        with key_lock:
            with self._lock:
                cached = self._entries.get(key)
            if cached is not None:
                return cached
            outcome = calibrate()
            with self._lock:
                # A concurrent fork reset may have emptied the map; storing the
                # freshly measured outcome is correct either way.
                self._entries[key] = outcome
            return outcome

    def peek(self, key: CalibrationKey) -> CalibrationOutcome | None:
        """Return the cached outcome without ever starting a calibration."""

        with self._lock:
            return self._entries.get(key)

    def discard_other_signatures(self, signature: RuntimeSignature) -> int:
        """Drop every entry measured under a different execution context.

        Called before each lookup, so a change of CPU affinity or thread
        environment does not merely miss the cache -- it removes the stale
        measurement, which is what keeps a long-lived process that is
        repeatedly re-pinned from accumulating calibrations that can never be
        valid again.  Returns how many were dropped, for the tests.
        """

        with self._lock:
            stale = [key for key in self._entries if key.signature != signature]
            for key in stale:
                del self._entries[key]
                self._key_locks.pop(key, None)
            return len(stale)

    def snapshot(self) -> dict[CalibrationKey, CalibrationOutcome]:
        with self._lock:
            return dict(self._entries)

    def is_empty(self) -> bool:
        """Whether no execution context has paid for a calibration yet."""

        with self._lock:
            return not self._entries

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._key_locks.clear()

    def invalidate_after_fork(self) -> None:
        """Rebuild the locks and discard every measurement, in the child.

        Two separate problems, one fix.  The child inherits the memory image,
        including a mutex another thread held at the instant of the fork; that
        thread does not exist in the child, so an inherited lock is a deadlock
        waiting to happen.  And the child is frequently *not* running under the
        parent's execution context -- a joblib or multiprocessing worker may be
        pinned to a subset of cores, or have had its thread environment
        rewritten before the fork returned -- so the parent's measurements do
        not necessarily describe it.

        Discarding is cheap: the child re-measures only if it meets the
        calibration gate, and only once.
        """

        self._lock = threading.Lock()
        self._key_locks = {}
        self._entries = {}
