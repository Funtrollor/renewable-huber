"""Array validation shared by training, scoring and inference; no estimator state."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .backends import ArrayBackend
from .backends.capabilities import capabilities_of
from .exceptions import BackendContractError, ValidationError


def _as_array(value: Any, name: str, backend: ArrayBackend) -> Any:
    _reject_sparse(value)
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    _reject_complex(value, name)
    try:
        return backend.asarray(value)
    except (BackendContractError, ValidationError):
        # Preserve the backend's precise contract, especially for CUDA tensors.
        raise
    except TypeError as error:
        raise TypeError("float() argument must be a string or a number") from error
    except ValueError as error:
        if name == "X":
            raise ValidationError(
                "X must be a two-dimensional numeric array. Reshape your data."
            ) from error
        raise ValidationError(f"{name} must be a one-dimensional numeric array") from error


def validate_features(
    X: ArrayLike, expected_features: int | None = None, backend: ArrayBackend | None = None
) -> Any:
    if backend is None:
        raise RuntimeError("an initialized backend is required for input validation")
    X_array = _as_array(X, "X", backend)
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


def validate_target(y: ArrayLike, expected_samples: int, backend: ArrayBackend) -> Any:
    y_array = _as_array(y, "y", backend)
    if len(y_array.shape) == 2 and y_array.shape[1] == 1:
        y_array = backend.reshape(y_array, (-1,))
    if len(y_array.shape) != 1:
        raise ValidationError("y must be a one-dimensional numeric array")
    if y_array.shape[0] != expected_samples:
        raise ValidationError("X and y must contain the same number of samples")
    if not backend.is_finite(y_array):
        raise ValidationError("y must not contain NaN or infinite values")
    return y_array


def validate_sample_weight(
    sample_weight: ArrayLike | None, expected_samples: int, backend: ArrayBackend
) -> tuple[Any | None, float]:
    if sample_weight is None:
        return None, float(expected_samples)
    weights = _as_array(sample_weight, "sample_weight", backend)
    if len(weights.shape) != 1:
        raise ValidationError("sample_weight must be a one-dimensional numeric array")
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


def feature_names(X: Any) -> np.ndarray | None:
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = list(columns)
    string_flags = [isinstance(name, str) for name in names]
    if any(string_flags) and not all(string_flags):
        raise ValidationError("X feature names must either all be strings or all be non-strings")
    if not all(string_flags):
        return None
    return np.asarray(names, dtype=object)


def _reject_sparse(value: Any) -> None:
    module = type(value).__module__
    if module == "sparse" or module.startswith(("scipy.sparse", "sparse.")):
        raise TypeError(
            "Sparse data was passed, but renewable-huber requires dense input; "
            "convert explicitly with X.toarray()"
        )


def _reject_complex(value: Any, name: str) -> None:
    dtype = getattr(value, "dtype", None)
    if dtype is not None and "complex" in str(dtype).lower():
        raise ValidationError(f"Complex data not supported for {name}")
