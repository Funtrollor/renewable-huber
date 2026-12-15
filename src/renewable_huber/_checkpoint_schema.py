"""Version-specific checkpoint metadata validation and migration; no backend I/O."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .exceptions import ValidationError

FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS = (1, FORMAT_VERSION)


def numeric_array(value: Any) -> np.ndarray:
    """Refuse objects, strings and complex arrays instead of silently coercing."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValidationError("checkpoint arrays must contain real numbers")
    return array


def decode_metadata(encoded: str) -> dict[str, Any]:
    """Apply legacy defaults only to the version that lacked the field."""
    record = json.loads(encoded)
    if not isinstance(record, dict):
        raise ValidationError("Invalid or corrupted renewable-huber checkpoint metadata")
    version = record.get("format_version")
    if type(version) is not int or version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValidationError("Unsupported renewable-huber checkpoint format")
    if not isinstance(record.get("config"), dict):
        raise ValidationError("Invalid renewable-huber checkpoint configuration")
    if version == 1:
        record["weight_sum"] = record.get("n_samples_seen")
    for key in ("n_features_in", "n_samples_seen", "batch_count"):
        if type(record.get(key)) is not int:
            raise ValidationError(f"Invalid or corrupted checkpoint: expected integer {key}")
    for key in ("previous_lambda", "weight_sum"):
        value = record.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValidationError(f"Invalid or corrupted checkpoint: expected finite {key}")
    if not isinstance(record.get("fit_intercept"), bool):
        raise ValidationError("Invalid or corrupted checkpoint: expected boolean fit_intercept")
    rows, batches = record["n_samples_seen"], record["batch_count"]
    if rows < 0 or batches < 0:
        raise ValidationError("state counters must be non-negative")
    if record["n_features_in"] < 1 or batches > rows or bool(rows) != bool(batches):
        raise ValidationError("Invalid or corrupted checkpoint: inconsistent stream counters")
    if rows == 0 and (record["weight_sum"] or record["previous_lambda"]):
        raise ValidationError("Invalid or corrupted checkpoint: inconsistent empty state")
    return record
