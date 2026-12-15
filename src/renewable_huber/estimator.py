"""Public scikit-learn-shaped API for renewable Huber regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .backends import ArrayBackend, resolve_backend
from .backends.capabilities import BackendCapabilities, capabilities_of
from .backends.cpu_dispatch import auto_cpu_dispatch_applies, select_cpu_backend
from .config import BackendName, DeviceName, DTypeName, EstimatorConfig, Penalty
from .core import UpdateDiagnostics, renewable_update
from .exceptions import BackendContractError, NotFittedError, ValidationError
from .metrics import r2_score
from .serialization import (
    FORMAT_VERSION,
    CheckpointPayload,
    read_checkpoint,
    write_checkpoint,
)
from .state import RenewableHuberState


@dataclass(frozen=True, slots=True)
class _PreparedBatch:
    """Everything one validated batch contributes to the state transition."""

    design: Any
    target: Any
    weights: Any | None
    batch_weight: float
    state: RenewableHuberState
    first_batch: bool
    feature_names: np.ndarray | None


class RenewableHuberRegressor:
    """Robust linear regression that can be updated one batch at a time.

    Parameters mirror :class:`~renewable_huber.config.EstimatorConfig`. The
    estimator executes on NumPy, CuPy/CUDA, PyTorch, or TensorFlow tensors on
    CPU/CUDA. TensorFlow is supported in its default eager-execution mode.

    Notes
    -----
    ``fit`` resets the state and processes its input as one batch. Use
    ``partial_fit`` repeatedly for a genuine streaming workflow. The retained
    state contains coefficients and an accumulated information matrix, never
    historical raw observations.
    """

    # Private fitted state. ``reset`` sets every one of these, so ``None`` means
    # "no batch consumed yet"; declared here so the type checker sees the
    # non-``None`` types the update path assigns.
    _backend: ArrayBackend | None
    _state: RenewableHuberState | None
    _diagnostics: UpdateDiagnostics | None
    _auto_cpu_pending: bool

    def __init__(
        self,
        *,
        tau: float = 1.345,
        penalty: Penalty = "none",
        lambda_scale: float = 1.0,
        bandwidth_scale: float = 1.0,
        fit_intercept: bool = True,
        max_iter: int = 100,
        tol: float = 1e-6,
        ridge: float = 1e-8,
        backend: BackendName = "auto",
        device: DeviceName = "auto",
        dtype: DTypeName = "float64",
        n_jobs: int | None = None,
        cuda_graphs: bool = False,
        cuda_fast_math: bool = False,
    ) -> None:
        self.tau = tau
        self.penalty = penalty
        self.lambda_scale = lambda_scale
        self.bandwidth_scale = bandwidth_scale
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.ridge = ridge
        self.backend = backend
        self.device = device
        self.dtype = dtype
        self.n_jobs = n_jobs
        self.cuda_graphs = cuda_graphs
        self.cuda_fast_math = cuda_fast_math

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters, compatible with scikit-learn cloning."""

        del deep
        return self._config().to_dict()

    def set_params(self, **params: object) -> RenewableHuberRegressor:
        """Set constructor parameters and invalidate any fitted state."""

        allowed = set(self.get_params())
        unknown = set(params) - allowed
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown parameter(s): {names}")
        for name, value in params.items():
            setattr(self, name, value)
        return self.reset()

    def reset(self) -> RenewableHuberRegressor:
        """Discard fitted state so a new stream can begin."""

        self._backend = None
        self._state = None
        self._diagnostics = None
        self._auto_cpu_pending = False
        for attribute in (
            "coef_",
            "intercept_",
            "n_features_in_",
            "feature_names_in_",
            "n_samples_seen_",
            "n_iter_",
            "backend_",
            "device_",
            "n_jobs_",
            "cuda_features_",
            "auto_dispatch_",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        return self

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> RenewableHuberRegressor:
        """Reset the estimator and fit a single initial batch."""

        return self.reset().partial_fit(X, y, sample_weight=sample_weight)

    def partial_fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> RenewableHuberRegressor:
        """Consume one batch while retaining only renewable summary state.

        ``sample_weight`` uses frequency-weight semantics: zero-weight rows are
        ignored numerically, and integer weights are equivalent to repeating
        rows. At least one row in every submitted batch must have positive
        weight.
        """

        config = self._config()
        config.validate()
        backend = getattr(self, "_backend", None)
        if backend is None:
            backend = self._initial_backend(config)

        prepared = self._prepare_batch(X, y, sample_weight, config, backend)
        backend, dispatched = self._apply_auto_cpu_dispatch(config, backend, prepared)
        try:
            next_state, diagnostics = self._run_update(backend, config, prepared)
        except Exception as error:
            # Only a backend this call chose on the caller's behalf may be
            # withdrawn, and then for any ordinary failure, not just a declared
            # unavailability: an engine the caller never asked for must not be
            # able to break their fit, whatever it raises. An explicitly
            # requested engine failing is the caller's answer, and silently
            # substituting another would hide it. Retrying on NumPy is safe
            # because nothing above has been mutated -- if the input is what is
            # wrong, NumPy raises its own error with the native one attached as
            # context.
            if not dispatched:
                raise
            backend = self._decline_auto_cpu_dispatch(config, error)
            next_state, diagnostics = self._run_update(backend, config, prepared)
        self._commit(backend, next_state, diagnostics, prepared)
        return self

    def predict(self, X: ArrayLike) -> Any:
        """Predict with the current streamed estimator state."""

        state = self._require_state()
        backend = self._require_backend()
        self._validate_feature_names(X)
        X_array = self._validate_features(X, state.n_features_in, backend)
        design = self._design_matrix(X_array, backend=backend)
        capabilities = capabilities_of(backend)
        if capabilities.native_predict is not None:
            prediction = capabilities.native_predict(design, state)
            self._sync_backend_attributes(capabilities)
            return prediction
        return backend.xp.matmul(design, state.coefficients)

    def predict_device(self, X: ArrayLike) -> Any:
        """Return a same-framework GPU vector for native CUDA device input.

        Accepts CUDA CuPy, PyTorch or TensorFlow eager input. Only the fitted
        parameters are uploaded; the data and output stay on device. Use
        predict() for the usual NumPy result and native engine reduction order.
        """
        state = self._require_state()
        backend = self._require_backend()
        project = capabilities_of(backend).device_predict
        if project is None:
            raise BackendContractError("predict_device requires backend='native_cuda'")
        self._validate_feature_names(X)
        return project(self._validate_features(X, state.n_features_in, backend), state)

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Return weighted or ordinary R²; device inputs must share one framework."""
        backend = self._require_backend()
        capabilities = capabilities_of(backend)
        if capabilities.native_score is not None:
            state = self._require_state()
            self._validate_feature_names(X)
            features = self._validate_features(X, state.n_features_in, backend)
            target = self._validate_target(y, features.shape[0], backend)
            weights, weight_sum = self._validate_sample_weight(
                sample_weight, features.shape[0], backend
            )
            score = capabilities.native_score(features, target, weights, weight_sum, state)
            self._sync_backend_attributes(capabilities)
            return score
        prediction = self.predict(X)
        target = self._validate_target(y, prediction.shape[0], backend)
        weights, weight_sum = self._validate_sample_weight(
            sample_weight, prediction.shape[0], backend
        )
        return r2_score(backend.xp, target, prediction, weights, weight_sum)

    @property
    def state_(self) -> RenewableHuberState:
        """Return a defensive copy of the renewable sufficient state."""

        return self._require_state().copy()

    @property
    def diagnostics_(self) -> UpdateDiagnostics:
        """Diagnostics generated by the most recently processed batch."""

        diagnostics = getattr(self, "_diagnostics", None)
        if diagnostics is None:
            raise NotFittedError("No batch has been processed")
        return diagnostics

    def state_dict(self) -> dict[str, object]:
        """Return portable model data for custom checkpointing integrations."""

        payload = self._checkpoint_payload()
        state = payload.state
        return {
            "config": payload.config,
            "coefficients": state.coefficients,
            "information": state.information,
            "n_samples_seen": state.n_samples_seen,
            "batch_count": state.batch_count,
            "previous_lambda": state.previous_lambda,
            "n_features_in": state.n_features_in,
            "fit_intercept": state.fit_intercept,
            "weight_sum": state.effective_weight,
            "feature_names_in": payload.feature_names,
        }

    def save(self, path: str | Path) -> Path:
        """Save configuration and sufficient state as a safe ``.npz`` checkpoint."""

        return write_checkpoint(self._checkpoint_payload(), path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        backend: BackendName | None = None,
        device: DeviceName | None = None,
        dtype: DTypeName | None = None,
    ) -> RenewableHuberRegressor:
        """Restore a model, optionally migrating its state to another backend."""

        return cls._from_checkpoint_payload(
            read_checkpoint(path),
            backend=backend,
            device=device,
            dtype=dtype,
        )

    def _checkpoint_payload(self) -> CheckpointPayload:
        """Project this fitted model onto the persistence boundary type.

        The state is copied to host arrays here, so the serialization layer
        never has to know which backend produced them. Diagnostics are left
        unset: no released checkpoint format records them, and inventing a
        last-batch summary the file cannot contain would be worse than absence.
        """

        state = self._require_state()
        backend = self._require_backend()
        host_state = RenewableHuberState(
            coefficients=backend.to_numpy(state.coefficients).copy(),
            information=backend.to_numpy(state.information).copy(),
            n_samples_seen=state.n_samples_seen,
            batch_count=state.batch_count,
            previous_lambda=state.previous_lambda,
            n_features_in=state.n_features_in,
            fit_intercept=state.fit_intercept,
            weight_sum=state.effective_weight,
        )
        return CheckpointPayload(
            format_version=FORMAT_VERSION,
            config=self.get_params(),
            state=host_state,
            feature_names=(
                self.feature_names_in_.tolist() if hasattr(self, "feature_names_in_") else None
            ),
        )

    @classmethod
    def _from_checkpoint_payload(
        cls,
        payload: CheckpointPayload,
        *,
        backend: BackendName | None = None,
        device: DeviceName | None = None,
        dtype: DTypeName | None = None,
    ) -> RenewableHuberRegressor:
        """Build an estimator of this class from a decoded checkpoint payload.

        ``cls`` is what gets constructed, so a subclass keeps its own type and
        any extra behaviour when it loads its own checkpoint.
        """

        config = dict(payload.config)
        if backend is not None:
            config["backend"] = backend
            # A backend change without an explicit device must not carry the
            # saved device forward: "auto" re-resolves it for the new backend.
            if device is None:
                config["device"] = "auto"
        if device is not None:
            config["device"] = device
        if dtype is not None:
            config["dtype"] = dtype
        try:
            model = cls(**config)
        except (KeyError, TypeError) as error:
            raise ValidationError("Invalid renewable-huber checkpoint configuration") from error
        model._restore_state(payload.state, feature_names=payload.feature_names)
        if payload.diagnostics is not None:
            model._diagnostics = payload.diagnostics
        return model

    def _restore_state(
        self, state: RenewableHuberState, *, feature_names: list[str] | None = None
    ) -> None:
        state.validate()
        config = self._config()
        config.validate()
        if state.fit_intercept != config.fit_intercept:
            raise ValidationError("checkpoint fit_intercept does not match configuration")
        # A restored stream is still an ``auto`` stream: the first batch it is
        # given afterwards gets the same one-off dispatch decision a fresh one
        # would, which is safe because the restored state is host NumPy either
        # way. Restoring alone never calibrates -- there is no batch shape yet.
        # Validate the destination precision before any upload or engine creation.
        # A valid float64 information matrix can overflow on migration to float32.
        with np.errstate(over="ignore"):
            coefficients = np.asarray(state.coefficients, dtype=config.dtype)
            information = np.asarray(state.information, dtype=config.dtype)
        if not np.isfinite(coefficients).all() or not np.isfinite(information).all():
            raise ValidationError(f"checkpoint values exceed the range of {config.dtype}")
        self._backend = self._initial_backend(config)
        self.backend_ = self._backend.name
        self.device_ = self._backend.device
        self._sync_backend_attributes(capabilities_of(self._backend))
        self._state = RenewableHuberState(
            coefficients=self._backend.asarray(coefficients),
            information=self._backend.asarray(information),
            n_samples_seen=state.n_samples_seen,
            batch_count=state.batch_count,
            previous_lambda=state.previous_lambda,
            n_features_in=state.n_features_in,
            fit_intercept=state.fit_intercept,
            weight_sum=state.effective_weight,
        )
        self.n_features_in_ = state.n_features_in
        self.n_samples_seen_ = state.n_samples_seen
        if feature_names is not None:
            if (
                not isinstance(feature_names, list)
                or len(feature_names) != state.n_features_in
                or not all(isinstance(name, str) for name in feature_names)
            ):
                raise ValidationError("checkpoint feature names do not match feature metadata")
            self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self._sync_public_coefficients()

    def _prepare_batch(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None,
        config: EstimatorConfig,
        backend: ArrayBackend,
    ) -> _PreparedBatch:
        """Validate one batch and assemble everything the update needs.

        Nothing here touches ``self``'s fitted state: a validation failure must
        leave the estimator exactly as it was.
        """

        state: RenewableHuberState | None = getattr(self, "_state", None)
        first_batch = state is None
        if state is not None:
            self._validate_feature_names(X)
        X_array, y_array = self._validate_batch(X, y, backend)
        weights, batch_weight = self._validate_sample_weight(
            sample_weight, X_array.shape[0], backend
        )

        feature_names = None
        if state is None:  # the first batch of a stream
            feature_names = self._feature_names(X)
            state = RenewableHuberState.empty(
                X_array.shape[1],
                fit_intercept=config.fit_intercept,
                xp=backend.xp,
                dtype=backend.dtype,
            )
        elif X_array.shape[1] != self.n_features_in_:
            raise ValidationError(
                f"X has {X_array.shape[1]} features, but RenewableHuberRegressor is expecting "
                f"{self.n_features_in_} features as input"
            )

        return _PreparedBatch(
            design=self._design_matrix(X_array, backend=backend),
            target=y_array,
            weights=weights,
            batch_weight=batch_weight,
            state=state,
            first_batch=first_batch,
            feature_names=feature_names,
        )

    def _commit(
        self,
        backend: ArrayBackend,
        next_state: RenewableHuberState,
        diagnostics: UpdateDiagnostics,
        prepared: _PreparedBatch,
    ) -> None:
        """Adopt a completed transition and project it onto the public attributes.

        Reached only after ``renewable_update`` returns, so a failed update
        leaves every fitted attribute untouched.
        """

        self._backend = backend
        self.backend_ = backend.name
        self.device_ = backend.device
        self._sync_backend_attributes(capabilities_of(backend))
        self._state = next_state
        self._diagnostics = diagnostics
        if prepared.first_batch:
            self.n_features_in_ = next_state.n_features_in
            if prepared.feature_names is not None:
                self.feature_names_in_ = prepared.feature_names
        self.n_samples_seen_ = next_state.n_samples_seen
        self.n_iter_ = diagnostics.iterations
        self._sync_public_coefficients()

    def _config(self) -> EstimatorConfig:
        return EstimatorConfig(
            tau=self.tau,
            penalty=self.penalty,
            lambda_scale=self.lambda_scale,
            bandwidth_scale=self.bandwidth_scale,
            fit_intercept=self.fit_intercept,
            max_iter=self.max_iter,
            tol=self.tol,
            ridge=self.ridge,
            backend=self.backend,
            device=self.device,
            dtype=self.dtype,
            n_jobs=self.n_jobs,
            cuda_graphs=self.cuda_graphs,
            cuda_fast_math=self.cuda_fast_math,
        )

    @staticmethod
    def _resolve_backend(
        config: EstimatorConfig, *, name: BackendName | None = None
    ) -> ArrayBackend:
        """Build the backend ``config`` names, or ``name`` when one is imposed.

        ``name`` is how the CPU auto-dispatch policy asks for a concrete engine
        without rewriting the configuration the caller supplied: ``backend``
        stays ``"auto"`` in ``get_params()`` and in every checkpoint.
        """

        resolved = config.backend if name is None else name
        native_threads = config.resolved_n_jobs() if resolved == "native_cpu" else None
        return resolve_backend(
            resolved,
            device=config.device,
            dtype=config.dtype,
            n_jobs=native_threads,
            cuda_graphs=config.cuda_graphs,
            cuda_fast_math=config.cuda_fast_math,
        )

    def _initial_backend(self, config: EstimatorConfig) -> ArrayBackend:
        """Resolve the backend a batch starts on and note a deferred CPU choice.

        ``backend="auto"`` on CPU cannot be decided here: the policy needs the
        batch shape, which is only known after validation. NumPy is therefore
        resolved first and may be replaced once the shape is in hand. That
        substitution is free because both CPU engines take, produce and store
        exactly the same host NumPy arrays.
        """

        backend = self._resolve_backend(config)
        self._auto_cpu_pending = auto_cpu_dispatch_applies(config.backend, config.device)
        return backend

    def _apply_auto_cpu_dispatch(
        self,
        config: EstimatorConfig,
        backend: ArrayBackend,
        prepared: _PreparedBatch,
    ) -> tuple[ArrayBackend, bool]:
        """Let the host policy replace NumPy with the native CPU engine.

        Runs at most once per stream -- on the first batch, or on the first
        batch after a checkpoint restore -- so an engine is never swapped
        mid-stream, and returns whether the backend in use was chosen by this
        policy rather than by the caller.
        """

        if not getattr(self, "_auto_cpu_pending", False):
            return backend, False
        self._auto_cpu_pending = False
        decision = select_cpu_backend(
            samples=int(prepared.design.shape[0]),
            parameters=int(prepared.design.shape[1]),
            dtype=config.dtype,
            penalty=config.penalty,
            n_threads=config.resolved_n_jobs(),
        )
        self.auto_dispatch_ = decision.as_dict()
        if decision.backend != "native_cpu":
            return backend, False
        try:
            return self._resolve_backend(config, name="native_cpu"), True
        except Exception as error:
            # Same rule as the update path: an engine the caller did not ask
            # for may not break their fit, whatever it raises on the way up.
            return backend, self._record_auto_cpu_withdrawal(
                f"the native CPU engine could not be constructed after calibration with "
                f"{type(error).__name__} ({error}); NumPy was used instead"
            )

    def _decline_auto_cpu_dispatch(self, config: EstimatorConfig, error: Exception) -> ArrayBackend:
        """Fall back to NumPy after a native engine this policy chose gave out."""

        self._record_auto_cpu_withdrawal(
            f"the native CPU engine failed on its first update with "
            f"{type(error).__name__} ({error}); NumPy was used instead"
        )
        return self._resolve_backend(config, name="numpy")

    def _record_auto_cpu_withdrawal(self, reason: str) -> bool:
        """Rewrite ``auto_dispatch_`` to say NumPy actually ran.  Always ``False``."""

        record = dict(getattr(self, "auto_dispatch_", {}))
        record.update(backend="numpy", reason=reason)
        self.auto_dispatch_ = record
        return False

    @staticmethod
    def _run_update(
        backend: ArrayBackend, config: EstimatorConfig, prepared: _PreparedBatch
    ) -> tuple[RenewableHuberState, UpdateDiagnostics]:
        return renewable_update(
            prepared.design,
            prepared.target,
            prepared.state,
            config,
            backend,
            sample_weight=prepared.weights,
            batch_weight=prepared.batch_weight,
        )

    def _validate_batch(self, X: ArrayLike, y: ArrayLike, backend: ArrayBackend) -> tuple[Any, Any]:
        X_array = self._validate_features(X, backend=backend)
        return X_array, self._validate_target(y, X_array.shape[0], backend)

    @staticmethod
    def _validate_features(
        X: ArrayLike, expected_features: int | None = None, backend: ArrayBackend | None = None
    ) -> Any:
        if backend is None:
            raise RuntimeError("an initialized backend is required for input validation")
        RenewableHuberRegressor._reject_sparse(X)
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        RenewableHuberRegressor._reject_complex(X, "X")
        try:
            X_array = backend.asarray(X)
        except BackendContractError:
            # A backend refusing input for a stated reason has already said
            # something more precise than the coercion message below. Only
            # an unrecognised TypeError means "this is not numeric data".
            raise
        except TypeError as error:
            raise TypeError("float() argument must be a string or a number") from error
        except ValidationError:
            # Same reasoning as BackendContractError above: ValidationError is
            # ours and already names the violated rule, while a raw ValueError
            # from array coercion carries no usable detail.
            raise
        except ValueError as error:
            raise ValidationError(
                "X must be a two-dimensional numeric array. Reshape your data."
            ) from error
        if len(X_array.shape) != 2:
            raise ValidationError("X must be a two-dimensional numeric array. Reshape your data.")
        if X_array.shape[0] == 0:
            raise ValidationError(
                f"Found array with 0 sample(s) (shape={X_array.shape}) while a minimum of 1 "
                "is required."
            )
        if X_array.shape[1] == 0:
            raise ValidationError(
                f"0 feature(s) (shape={X_array.shape}) while a minimum of 1 is required."
            )
        if expected_features is not None and X_array.shape[1] != expected_features:
            raise ValidationError(
                f"X has {X_array.shape[1]} features, but RenewableHuberRegressor is expecting "
                f"{expected_features} features as input"
            )
        if not backend.is_finite(X_array):
            raise ValidationError("X must not contain NaN or infinite values")
        return X_array

    @staticmethod
    def _validate_target(y: ArrayLike, expected_samples: int, backend: ArrayBackend) -> Any:
        RenewableHuberRegressor._reject_sparse(y)
        if hasattr(y, "to_numpy"):
            y = y.to_numpy()
        RenewableHuberRegressor._reject_complex(y, "y")
        try:
            y_array = backend.asarray(y)
            if len(y_array.shape) == 2 and y_array.shape[1] == 1:
                y_array = backend.reshape(y_array, (-1,))
            if len(y_array.shape) != 1:
                raise ValidationError("y must be a one-dimensional numeric array")
        except BackendContractError:
            # A backend refusing input for a stated reason has already said
            # something more precise than the coercion message below. Only
            # an unrecognised TypeError means "this is not numeric data".
            raise
        except TypeError as error:
            raise TypeError("float() argument must be a string or a number") from error
        except ValidationError:
            # Same reasoning as BackendContractError above: ValidationError is
            # ours and already names the violated rule, while a raw ValueError
            # from array coercion carries no usable detail.
            raise
        except ValueError as error:
            raise ValidationError("y must be a one-dimensional numeric array") from error
        if y_array.shape[0] != expected_samples:
            raise ValidationError("X and y must contain the same number of samples")
        if not backend.is_finite(y_array):
            raise ValidationError("y must not contain NaN or infinite values")
        return y_array

    @staticmethod
    def _validate_sample_weight(
        sample_weight: ArrayLike | None, expected_samples: int, backend: ArrayBackend
    ) -> tuple[Any | None, float]:
        if sample_weight is None:
            return None, float(expected_samples)
        RenewableHuberRegressor._reject_sparse(sample_weight)
        if hasattr(sample_weight, "to_numpy"):
            sample_weight = sample_weight.to_numpy()
        RenewableHuberRegressor._reject_complex(sample_weight, "sample_weight")
        try:
            weights = backend.asarray(sample_weight)
            if len(weights.shape) != 1:
                raise ValidationError("sample_weight must be a one-dimensional numeric array")
        except BackendContractError:
            # A backend refusing input for a stated reason has already said
            # something more precise than the coercion message below. Only
            # an unrecognised TypeError means "this is not numeric data".
            raise
        except TypeError as error:
            raise TypeError("float() argument must be a string or a number") from error
        except ValidationError:
            # Same reasoning as BackendContractError above: ValidationError is
            # ours and already names the violated rule, while a raw ValueError
            # from array coercion carries no usable detail.
            raise
        except ValueError as error:
            raise ValidationError(
                "sample_weight must be a one-dimensional numeric array"
            ) from error
        if weights.shape[0] != expected_samples:
            raise ValidationError("sample_weight and X must contain the same number of samples")
        if not backend.is_finite(weights):
            raise ValidationError("sample_weight must not contain NaN or infinite values")
        capabilities = capabilities_of(backend)
        minimum = (
            capabilities.minimum_scalar(weights)
            if capabilities.minimum_scalar is not None
            else backend.scalar(backend.xp.min(weights))
        )
        if minimum < 0:
            raise ValidationError("sample_weight must be non-negative")
        weight_sum = (
            capabilities.sum_scalar(weights)
            if capabilities.sum_scalar is not None
            else backend.scalar(backend.xp.sum(weights))
        )
        if not np.isfinite(weight_sum):
            raise ValidationError("sample_weight must have a finite sum")
        if weight_sum <= 0:
            raise ValidationError("sample_weight cannot be all zero")
        return weights, weight_sum

    def _design_matrix(self, X: Any, *, backend: ArrayBackend | None = None) -> Any:
        # A backend that owns the design matrix (native CUDA) receives the raw
        # features for both updates and predictions and appends the intercept
        # on device; widening a CUDA DLPack tensor here would need an implicit
        # device-to-host copy. Every other backend gets the expanded matrix.
        if backend is not None:
            capabilities = capabilities_of(backend)
            if capabilities.native_design_matrix is not None:
                return capabilities.native_design_matrix(X, fit_intercept=self.fit_intercept)
        if self.fit_intercept:
            if backend is None:
                backend = self._require_backend()
            return backend.xp.column_stack((X, backend.xp.ones(X.shape[0], dtype=backend.dtype)))
        return X

    def _validate_feature_names(self, X: Any) -> None:
        incoming = self._feature_names(X)
        fitted = getattr(self, "feature_names_in_", None)
        if incoming is None or fitted is None:
            return
        if not np.array_equal(incoming, fitted):
            raise ValidationError(
                "X feature names must match the names and order used during the first batch"
            )

    @staticmethod
    def _feature_names(X: Any) -> np.ndarray | None:
        columns = getattr(X, "columns", None)
        if columns is None:
            return None
        names = list(columns)
        string_flags = [isinstance(name, str) for name in names]
        if any(string_flags) and not all(string_flags):
            raise ValidationError(
                "X feature names must either all be strings or all be non-strings"
            )
        if not all(string_flags):
            return None
        return np.asarray(names, dtype=object)

    @staticmethod
    def _reject_sparse(value: Any) -> None:
        module = type(value).__module__
        if module == "sparse" or module.startswith(("scipy.sparse", "sparse.")):
            raise TypeError(
                "Sparse data was passed, but renewable-huber requires dense input; "
                "convert explicitly with X.toarray()"
            )

    @staticmethod
    def _reject_complex(value: Any, name: str) -> None:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and "complex" in str(dtype).lower():
            raise ValidationError(f"Complex data not supported for {name}")

    def _sync_backend_attributes(self, capabilities: BackendCapabilities) -> None:
        """Project the backend's live reports onto the public fitted attributes.

        ``n_jobs_`` is always set, to ``None`` when the backend does not report
        one. ``cuda_features_`` is only created by a backend that has them, so
        its absence stays meaningful on non-CUDA backends.
        """

        self.n_jobs_ = capabilities.read_n_jobs() if capabilities.read_n_jobs else None
        if capabilities.read_cuda_features is not None:
            features = capabilities.read_cuda_features()
            if features is not None:
                self.cuda_features_ = dict(features)

    def _sync_public_coefficients(self) -> None:
        state = self._require_state()
        backend = self._require_backend()
        if state.fit_intercept:
            self.coef_ = backend.copy(state.coefficients[:-1])
            self.intercept_ = backend.scalar(state.coefficients[-1])
        else:
            self.coef_ = backend.copy(state.coefficients)
            self.intercept_ = 0.0

    def _require_state(self) -> RenewableHuberState:
        state = getattr(self, "_state", None)
        if state is None:
            raise NotFittedError("Call fit or partial_fit before using this estimator")
        return state

    def _require_backend(self) -> ArrayBackend:
        backend = getattr(self, "_backend", None)
        if backend is None:
            raise NotFittedError("Call fit or partial_fit before using this estimator")
        return backend

    def __sklearn_is_fitted__(self) -> bool:
        """Allow scikit-learn's ``check_is_fitted`` to inspect the adapter."""

        return getattr(self, "_state", None) is not None
