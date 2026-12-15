"""Schema-v2 measurements, timing contracts and runtime fingerprints."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Any

MEASUREMENT_SCHEMA_VERSION = 2
NATIVE_ENGINES = frozenset(
    {"rust_native_cpu", "native_cuda_host_input", "native_cuda_device_input"}
)
GPU_ENGINES = frozenset(
    {
        "cupy_cuda_host_input",
        "cupy_cuda_device_input",
        "native_cuda_host_input",
        "native_cuda_device_input",
    }
)
NATIVE_CUDA_ENGINES = frozenset({"native_cuda_host_input", "native_cuda_device_input"})
DIRECT_COMPETITORS = {
    "rust_native_cpu": "numpy_cpu",
    "native_cuda_host_input": "cupy_cuda_host_input",
    "native_cuda_device_input": "cupy_cuda_device_input",
}
#: The ``environment`` section in which each native engine's extension
#: reports its own ``version()`` metadata.
NATIVE_METADATA_SECTIONS = {
    "rust_native_cpu": "native_cpu",
    "native_cuda_host_input": "native_cuda_abi",
    "native_cuda_device_input": "native_cuda_abi",
}
#: Native extension interface versions. They are part of every native
#: fingerprint; only an interleaved A/B that explicitly opts in to comparing
#: across a native ABI/API change may leave them out, and nothing else.
NATIVE_VERSION_FIELDS = ("abi_version", "python_api_version")


@dataclass(frozen=True, slots=True)
class MeasurementKey:
    """Everything that must agree before two timings may be compared."""

    engine: str
    shape_name: str
    samples: int
    features: int
    batch_size: int
    dtype: str
    penalty: str
    dataset_seed: int
    dataset_sha256: str
    max_iter: int
    tol: float
    lifecycle: str
    operation: str
    input_location: str
    includes_input_transfer: bool
    includes_engine_initialization: bool
    includes_engine_destruction: bool
    releases_backend_cache: bool
    resident_engine: bool
    state_reset_timed: bool
    timer: str
    sample_aggregation: str
    minimum_sample_seconds: float
    gc_collected_before_sample: bool
    gc_disabled_during_timing: bool


def measurement_key(case: Mapping[str, Any]) -> MeasurementKey:
    """Extract a strict comparison key from a schema-v2 benchmark case."""

    shape = _mapping(case, "shape")
    result = _mapping(case, "result")
    try:
        return MeasurementKey(
            engine=_string(case, "engine"),
            shape_name=_string(shape, "name"),
            samples=_positive_int(shape, "samples"),
            features=_positive_int(shape, "features"),
            batch_size=_positive_int(shape, "batch_size"),
            dtype=_string(case, "dtype"),
            penalty=_string(case, "penalty"),
            dataset_seed=_non_negative_int(case, "dataset_seed"),
            dataset_sha256=_string(case, "dataset_sha256"),
            max_iter=_positive_int(case, "max_iter"),
            tol=_positive_float(case, "tol"),
            lifecycle=_string(result, "lifecycle"),
            operation=_string(result, "operation"),
            input_location=_string(result, "input_location"),
            includes_input_transfer=_bool(result, "includes_input_transfer"),
            includes_engine_initialization=_bool(result, "includes_engine_initialization"),
            # Early schema-v2 captures accidentally timed temporary-model
            # teardown and did not record it. Treat omission as the historical
            # True contract so those records never compare with corrected
            # operation-only captures that explicitly report False.
            includes_engine_destruction=(
                _bool(result, "includes_engine_destruction")
                if "includes_engine_destruction" in result
                else True
            ),
            # Cold records predating deterministic cleanup can retain one
            # native engine per repetition until the next cyclic collection.
            releases_backend_cache=(
                _bool(result, "releases_backend_cache")
                if "releases_backend_cache" in result
                else False
            ),
            resident_engine=_bool(result, "resident_engine"),
            state_reset_timed=_bool(result, "state_reset_timed"),
            # Historical schema-v2 records used one perf_counter interval per
            # sample and did not isolate cyclic GC. Keep those defaults
            # explicit so they cannot be compared with block-sampled records.
            timer=str(result.get("timer", "time.perf_counter")),
            sample_aggregation=str(result.get("sample_aggregation", "single_operation")),
            minimum_sample_seconds=_optional_non_negative_float(
                result, "minimum_sample_seconds", default=0.0
            ),
            gc_collected_before_sample=_optional_bool(
                result, "gc_collected_before_sample", default=False
            ),
            gc_disabled_during_timing=_optional_bool(
                result, "gc_disabled_during_timing", default=False
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid benchmark case: {error}") from error


def validate_record(record: Mapping[str, Any]) -> None:
    """Reject legacy or malformed records before they reach a performance gate.

    Schema v1 combines unlike lifecycles for the CUDA path.  Treating its
    values as a hard gate would turn an apples-to-oranges comparison into a
    pass/fail decision, so a new schema-v2 baseline must be captured first.
    """

    if record.get("schema") != "renewable-huber-shape-sweep":
        raise ValueError("record is not a renewable-huber shape sweep")
    if record.get("schema_version") != MEASUREMENT_SCHEMA_VERSION:
        raise ValueError(
            "performance gates require shape-sweep schema version "
            f"{MEASUREMENT_SCHEMA_VERSION}; recapture this baseline"
        )
    cases = record.get("cases")
    if not isinstance(cases, list):
        raise ValueError("record cases must be a list")
    # Only consulted for a native CUDA case that claims a penalty; a missing
    # or malformed environment then counts as no evidence of L1 support.
    environment = record.get("environment")
    keys: set[MeasurementKey] = set()
    for case in cases:
        if not isinstance(case, Mapping):
            raise ValueError("record contains a non-object benchmark case")
        key = measurement_key(case)
        if key in keys:
            raise ValueError(f"record contains duplicate benchmark case {key}")
        keys.add(key)
        timings = _timings(case)
        result = _mapping(case, "result")
        _validate_series(result, "iterations", _median_iterations(result), len(timings))
        _validate_series(result, "final_objectives", _median_final_objective(result), len(timings))
        _all_batches_converged(result)
        _validate_sampling_result(result, key)
        _validate_timing_contract(key, environment)


def _validate_series(
    result: Mapping[str, Any], field: str, summary: float | None, count: int
) -> None:
    """Legacy records may omit a series, but a supplied series is authoritative."""
    if field not in result:
        return
    values = result[field]
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"benchmark {field} must contain one value per timing")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not isfinite(value)
        or (field == "iterations" and value < 0)
        for value in values
    ):
        raise ValueError(f"benchmark {field} contains an invalid sample")
    if median(values) != summary:
        raise ValueError(f"benchmark {field} samples disagree with their median")


def hardware_fingerprint(
    record: Mapping[str, Any],
    engine: str,
    *,
    include_native_versions: bool = True,
) -> tuple[tuple[str, str], ...]:
    """Return the runner attributes relevant to a CPU or GPU measurement.

    ``include_native_versions=False`` drops exactly the native extension's
    ``abi_version`` and ``python_api_version``; every hardware, driver,
    runtime, provider and transport field is still returned.
    """

    environment = _mapping(record, "environment")
    version_fields = NATIVE_VERSION_FIELDS if include_native_versions else ()
    fields = [
        "platform",
        "processor",
        "python",
        "numpy",
        "threading",
        "process_affinity",
        "numpy_blas_provider",
        "perf_counter",
    ]
    if engine in GPU_ENGINES:
        fields.extend(["gpu", "gpu_compute_capability", "cuda_runtime", "cupy"])
    fingerprint = [(field, _normalise_metadata(environment.get(field))) for field in fields]
    if engine == "rust_native_cpu":
        fingerprint.extend(
            _nested_fingerprint(
                environment,
                "native_cpu",
                (
                    *version_fields,
                    "linear_algebra_provider",
                    "parallel_provider",
                    "parallel_threads",
                ),
            )
        )
    elif engine in NATIVE_CUDA_ENGINES:
        native_cuda_fields = [
            *version_fields,
            "driver_version",
            "runtime_version",
        ]
        if engine == "native_cuda_device_input":
            native_cuda_fields.append("device_input")
        fingerprint.extend(
            _nested_fingerprint(
                environment,
                "native_cuda_abi",
                tuple(native_cuda_fields),
            )
        )
    return tuple(fingerprint)


def native_versions(record: Mapping[str, Any], engine: str) -> dict[str, Any]:
    """Return the recorded native interface versions for a native engine.

    A field the record does not carry is returned as ``None`` rather than
    omitted, so evidence built from it cannot silently drop a side.
    """

    section = NATIVE_METADATA_SECTIONS.get(engine)
    if section is None:
        raise ValueError(f"{engine!r} is not a native engine")
    environment = record.get("environment")
    metadata = environment.get(section) if isinstance(environment, Mapping) else None
    mapping = metadata if isinstance(metadata, Mapping) else {}
    return {field: mapping.get(field) for field in NATIVE_VERSION_FIELDS}


def _timings(case: Mapping[str, Any]) -> tuple[float, ...]:
    result = _mapping(case, "result")
    raw_seconds = result.get("seconds")
    if not isinstance(raw_seconds, list) or not raw_seconds:
        raise ValueError("benchmark case result.seconds must be a non-empty list")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in raw_seconds):
        raise ValueError("benchmark timings must be numeric")
    seconds = tuple(float(value) for value in raw_seconds)
    if any(not isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("benchmark timings must be positive finite numbers")
    return seconds


def _median_final_objective(result: Mapping[str, Any]) -> float | None:
    value = result.get("median_final_objective")
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError("benchmark median_final_objective must be a finite number")
    return float(value)


def _median_iterations(result: Mapping[str, Any]) -> float:
    value = result.get("median_iterations")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("benchmark result is missing numeric median_iterations")
    iterations = float(value)
    if not isfinite(iterations) or iterations < 0:
        raise ValueError("benchmark median_iterations must be a non-negative finite number")
    return iterations


def _all_batches_converged(result: Mapping[str, Any]) -> bool:
    value = result.get("all_batches_converged")
    if not isinstance(value, bool):
        raise ValueError("benchmark all_batches_converged must be a boolean")
    return value


def _mapping(value: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    nested = value.get(field)
    if not isinstance(nested, Mapping):
        raise ValueError(f"{field} must be an object")
    return nested


def _string(value: Mapping[str, Any], field: str) -> str:
    result = value[field]
    if not isinstance(result, str) or not result:
        raise ValueError(f"{field} must be a non-empty string")
    return result


def _positive_int(value: Mapping[str, Any], field: str) -> int:
    result = value[field]
    if not isinstance(result, int) or isinstance(result, bool) or result <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return result


def _non_negative_int(value: Mapping[str, Any], field: str) -> int:
    result = value[field]
    if not isinstance(result, int) or isinstance(result, bool) or result < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return result


def _positive_float(value: Mapping[str, Any], field: str) -> float:
    result = value[field]
    if (
        not isinstance(result, (int, float))
        or isinstance(result, bool)
        or not isfinite(float(result))
        or result <= 0
    ):
        raise ValueError(f"{field} must be a positive finite number")
    return float(result)


def _bool(value: Mapping[str, Any], field: str) -> bool:
    result = value[field]
    if not isinstance(result, bool):
        raise ValueError(f"{field} must be a boolean")
    return result


def _optional_bool(value: Mapping[str, Any], field: str, *, default: bool) -> bool:
    if field not in value:
        return default
    return _bool(value, field)


def _optional_non_negative_float(value: Mapping[str, Any], field: str, *, default: float) -> float:
    if field not in value:
        return default
    result = value[field]
    if (
        not isinstance(result, (int, float))
        or isinstance(result, bool)
        or not isfinite(float(result))
        or result < 0
    ):
        raise ValueError(f"{field} must be a non-negative finite number")
    return float(result)


def _validate_sampling_result(result: Mapping[str, Any], key: MeasurementKey) -> None:
    repetitions = result.get("sample_repetitions", 1)
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions < 1:
        raise ValueError("sample_repetitions must be a positive integer")
    calibration_runs = result.get("sampling_calibration_runs", 0)
    if (
        not isinstance(calibration_runs, int)
        or isinstance(calibration_runs, bool)
        or calibration_runs < 0
    ):
        raise ValueError("sampling_calibration_runs must be a non-negative integer")
    if key.timer != "time.perf_counter":
        raise ValueError("shape-sweep timing must use time.perf_counter")
    if key.sample_aggregation not in {"single_operation", "arithmetic_mean"}:
        raise ValueError("unknown sample_aggregation")
    if key.sample_aggregation == "single_operation" and repetitions != 1:
        raise ValueError("single_operation samples must have one repetition")


def _normalise_metadata(value: Any) -> str:
    if value is None:
        return "<missing>"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return str(value)


def _nested_fingerprint(
    environment: Mapping[str, Any],
    section: str,
    fields: Iterable[str],
) -> list[tuple[str, str]]:
    metadata = environment.get(section)
    mapping = metadata if isinstance(metadata, Mapping) else {}
    return [(f"{section}.{field}", _normalise_metadata(mapping.get(field))) for field in fields]


def _records_native_cuda_l1_support(environment: Any) -> bool:
    """Return whether a record's own native CUDA metadata shows L1 support.

    ABI 2 added the L1 penalty to the native CUDA engine, and Python API 4
    advertises it in ``supported_penalties``. Either one recorded at capture
    time is evidence; anything else, including no metadata, is not.
    """

    metadata = environment.get("native_cuda_abi") if isinstance(environment, Mapping) else None
    if not isinstance(metadata, Mapping):
        return False
    abi_version = metadata.get("abi_version")
    if isinstance(abi_version, int) and not isinstance(abi_version, bool) and abi_version >= 2:
        return True
    penalties = metadata.get("supported_penalties")
    return isinstance(penalties, (list, tuple)) and "l1" in penalties


def _validate_timing_contract(key: MeasurementKey, environment: Any) -> None:
    """Reject records whose labels disagree with the measured lifecycle."""

    if key.lifecycle == "cold":
        expected = (True, False, True)
    elif key.lifecycle == "steady":
        expected = (False, True, False)
        if key.operation == "fit":
            raise ValueError("steady fit is not a valid public benchmark contract")
    else:
        raise ValueError("lifecycle must be 'cold' or 'steady'")
    observed = (
        key.includes_engine_initialization,
        key.resident_engine,
        key.state_reset_timed,
    )
    if observed != expected:
        raise ValueError(
            "lifecycle labels do not match initialization/residency/reset timing policy"
        )
    expected_transport = {
        "numpy_cpu": ("host", False),
        "rust_native_cpu": ("host", False),
        "cupy_cuda_host_input": ("host", True),
        "cupy_cuda_device_input": ("device", False),
        "native_cuda_host_input": ("host", True),
        "native_cuda_device_input": ("device", False),
    }.get(key.engine)
    if (
        expected_transport is not None
        and (
            key.input_location,
            key.includes_input_transfer,
        )
        != expected_transport
    ):
        raise ValueError("engine labels do not match its input-transfer policy")
    if key.engine in NATIVE_CUDA_ENGINES and key.penalty != "none":
        if key.penalty != "l1":
            raise ValueError(f"native CUDA benchmark records may not claim penalty {key.penalty!r}")
        if not _records_native_cuda_l1_support(environment):
            raise ValueError(
                "native CUDA benchmark records may claim L1 support only when the "
                "recorded native_cuda_abi shows abi_version >= 2 or lists 'l1' in "
                "supported_penalties; an ABI 1 engine implements only penalty 'none'"
            )
