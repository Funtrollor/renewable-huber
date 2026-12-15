"""CUDA workload with NVTX ranges for Nsight Systems and Nsight Compute."""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmarks.shape_sweep.source_root import (  # noqa: E402
    assert_measuring,
    put_source_on_path,
)

MEASURED_ROOT = put_source_on_path()

import renewable_huber  # noqa: E402
from renewable_huber import RenewableHuberRegressor  # noqa: E402
from renewable_huber.state import RenewableHuberState  # noqa: E402
from scripts.benchmarks.shape_sweep.shapes import (  # noqa: E402
    Shape,
    _dataset_checksum,
)
from scripts.benchmarks.shape_sweep.shapes import make_batches as make_sweep_batches  # noqa: E402
from scripts.benchmarks.shape_sweep.timing import _restore_empty_state  # noqa: E402


def _git_revision(root: Path = MEASURED_ROOT) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def _checked_revision(root: Path, expected: str | None) -> str:
    """Validate launcher metadata against Git when available inside the trace."""
    actual = _git_revision(root)
    if expected is None:
        return actual
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError("expected a full Git commit SHA")
    if actual not in ("unknown", expected):
        raise ValueError(f"source changed during profiling: expected {expected}, got {actual}")
    return expected


def make_batches(
    *,
    samples: int,
    features: int,
    batch_size: int,
    dtype: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    array_dtype = np.dtype(dtype)
    X = rng.normal(size=(samples, features)).astype(array_dtype)
    coefficients = rng.normal(size=features).astype(array_dtype)
    y = X @ coefficients + rng.normal(scale=0.2, size=samples).astype(array_dtype)
    outlier_rows = np.arange(0, samples, max(100, samples // 100))
    y[outlier_rows] += rng.normal(scale=8.0, size=outlier_rows.size).astype(array_dtype)
    return [
        (X[start : start + batch_size], y[start : start + batch_size])
        for start in range(0, samples, batch_size)
    ]


def _install_phase_ranges() -> None:
    """Mark the estimator's three phases of ``partial_fit`` with NVTX ranges.

    ``phase/prepare`` is input validation and batch assembly, ``phase/update``
    is the backend call (for native engines: Python core, PyO3 binding, the C
    ABI solve and result decoding), and ``phase/commit`` adopts the new state.
    The summarizer splits ``phase/update`` further at its first and last CUDA
    API call. This wraps private methods of this process's estimator class
    only; nothing in the library changes.
    """

    from cupyx.profiler import time_range

    def ranged(name: str, function: Any) -> Any:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with time_range(f"phase/{name}", color_id=6):
                return function(*args, **kwargs)

        return wrapper

    estimator = RenewableHuberRegressor
    estimator._prepare_batch = ranged("prepare", estimator._prepare_batch)  # type: ignore[method-assign]
    # The released 0.7.1 estimator used a static method. Retain the descriptor
    # when profiling both source trees with the same measurement harness.
    update = ranged("update", estimator._run_update)
    if isinstance(inspect.getattr_static(estimator, "_run_update"), staticmethod):
        update = staticmethod(update)
    estimator._run_update = update  # type: ignore[method-assign]
    estimator._commit = ranged("commit", estimator._commit)  # type: ignore[method-assign]


def _fit(
    batches: list[tuple[Any, Any]],
    *,
    dtype: str,
    penalty: str,
    max_iter: int,
    tol: float,
    annotate_batches: bool,
    backend: str,
    model: RenewableHuberRegressor | None = None,
    batch_iterations: list[int] | None = None,
) -> tuple[int, bool]:
    from cupyx.profiler import time_range

    if model is None:
        model = RenewableHuberRegressor(
            backend=backend,
            device="cuda",
            dtype=dtype,
            penalty=penalty,
            max_iter=max_iter,
            tol=tol,
        )
    iterations = 0
    converged = True
    for batch_index, (X_batch, y_batch) in enumerate(batches):
        if annotate_batches:
            with time_range(f"profile/batch-{batch_index}", color_id=batch_index % 8):
                model.partial_fit(X_batch, y_batch)
        else:
            model.partial_fit(X_batch, y_batch)
        iterations += model.diagnostics_.iterations
        if batch_iterations is not None:
            batch_iterations.append(int(model.diagnostics_.iterations))
        converged = converged and model.diagnostics_.converged
    return iterations, converged


def _restore_empty_native_model(
    model: RenewableHuberRegressor,
    empty_state: RenewableHuberState,
) -> None:
    """Reset one resident native engine without timing handle construction."""

    # Restore the very same snapshot to both mirrors. Assigning a second
    # copy changes its token and forces a redundant restore in batch zero.
    _restore_empty_state(model, empty_state)


def _metadata(
    cp: Any,
    args: argparse.Namespace,
    elapsed: list[float],
    iteration_counts: list[int],
    batch_iterations: list[list[int]],
    convergence: list[bool],
    cuda_features: dict[str, Any] | None,
) -> dict[str, Any]:
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = properties["name"]
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    metadata = {
        "schema": "renewable-huber-nsight-profile",
        "schema_version": 2,
        "git_revision": _checked_revision(MEASURED_ROOT, args.measured_revision),
        "benchmark_harness_git_revision": _checked_revision(PROJECT_ROOT, args.harness_revision),
        "dataset_sha256": args.dataset_sha256,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "gpu": name,
        "gpu_compute_capability": f"{properties['major']}.{properties['minor']}",
        "configuration": {
            "samples": args.samples,
            "features": args.features,
            "batch_size": args.batch_size,
            "batches": (args.samples + args.batch_size - 1) // args.batch_size,
            "dtype": args.dtype,
            "penalty": args.penalty,
            "input_location": args.input_location,
            "engine": args.engine,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "cuda_graphs": args.cuda_graphs,
            "cuda_fast_math": args.cuda_fast_math,
            "seed": args.seed,
            "dataset": args.dataset,
            "phase_ranges": args.phase_ranges,
            "resident_engine": args.engine == "native_cuda",
            "includes_engine_initialization": args.engine != "native_cuda",
            "engine_prime_runs": 1 if args.engine == "native_cuda" else 0,
            "repeat_state_reset": (
                "restore_empty_state_outside_timing"
                if args.engine == "native_cuda"
                else "new_estimator"
            ),
        },
        "elapsed_seconds": elapsed,
        "iteration_counts": iteration_counts,
        "batch_iterations": batch_iterations,
        "all_batches_converged": all(convergence),
    }
    if cuda_features is not None:
        metadata["cuda_features"] = cuda_features
    if args.engine == "native_cuda":
        from renewable_huber import _native_cuda

        metadata["native_cuda_abi"] = _native_cuda.version()
    return metadata


def main() -> int:
    # Unit tests may import the helpers alongside an installed wheel. Only
    # the executable profiler must actually be measuring the selected tree.
    assert_measuring(renewable_huber.__file__)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--features", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=32_768)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--penalty", choices=("none", "l1"), default="none")
    parser.add_argument("--engine", choices=("cupy", "native_cuda"), default="cupy")
    parser.add_argument("--input-location", choices=("host", "device"), default="device")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--cuda-fast-math", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dataset",
        choices=("profile", "sweep"),
        default="profile",
        help="Use sweep and its case-specific dataset_seed for a shape-sweep comparison",
    )
    parser.add_argument(
        "--phase-ranges",
        action="store_true",
        help="add phase/prepare, phase/update and phase/commit NVTX ranges",
    )
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--measured-revision", help="commit resolved before starting Nsight")
    parser.add_argument("--harness-revision", help="harness commit resolved before starting Nsight")
    args = parser.parse_args()
    if (
        args.samples < 1
        or args.features < 1
        or args.batch_size < 1
        or args.warmup < 0
        or args.repeats < 1
    ):
        parser.error("sizes and repeats must be positive; warmup must be non-negative")
    if (args.cuda_graphs or args.cuda_fast_math) and args.engine != "native_cuda":
        parser.error("CUDA tuning flags require --engine native_cuda")
    if args.cuda_fast_math and args.dtype != "float32":
        parser.error("--cuda-fast-math requires --dtype float32")

    try:
        import cupy as cp
        from cupyx.profiler import time_range
    except ImportError as error:
        parser.error(f"CuPy CUDA is required: {error}")

    if args.dataset == "sweep":
        shape = Shape("profile", args.samples, args.features, args.batch_size)
        host_batches = make_sweep_batches(shape, seed=args.seed, dtype=args.dtype)
    else:
        host_batches = make_batches(
            samples=args.samples,
            features=args.features,
            batch_size=args.batch_size,
            dtype=args.dtype,
            seed=args.seed,
        )
    args.dataset_sha256 = _dataset_checksum(host_batches)
    if args.input_location == "device":
        batches = [(cp.asarray(X), cp.asarray(y)) for X, y in host_batches]
    else:
        batches = host_batches
    cp.cuda.get_current_stream().synchronize()

    native_model = None
    native_empty_state = None
    with time_range("warmup", color_id=7):
        if args.engine == "native_cuda":
            native_model = RenewableHuberRegressor(
                backend=args.engine,
                device="cuda",
                dtype=args.dtype,
                penalty=args.penalty,
                max_iter=args.max_iter,
                tol=args.tol,
                cuda_graphs=args.cuda_graphs,
                cuda_fast_math=args.cuda_fast_math,
            )
            # Prime CUDA handles and the maximum batch workspace once. This
            # mirrors the shape-sweep protocol and is deliberately outside
            # every measured repeat, even when --warmup=0.
            _fit(
                batches,
                dtype=args.dtype,
                penalty=args.penalty,
                max_iter=args.max_iter,
                tol=args.tol,
                annotate_batches=False,
                backend=args.engine,
                model=native_model,
            )
            native_empty_state = RenewableHuberState.empty(
                native_model.n_features_in_,
                fit_intercept=native_model.fit_intercept,
                xp=np,
                dtype=np.dtype(args.dtype),
            )
            for _ in range(args.warmup):
                _restore_empty_native_model(native_model, native_empty_state)
                _fit(
                    batches,
                    dtype=args.dtype,
                    penalty=args.penalty,
                    max_iter=args.max_iter,
                    tol=args.tol,
                    annotate_batches=False,
                    backend=args.engine,
                    model=native_model,
                )
        else:
            for _ in range(args.warmup):
                _fit(
                    batches,
                    dtype=args.dtype,
                    penalty=args.penalty,
                    max_iter=args.max_iter,
                    tol=args.tol,
                    annotate_batches=False,
                    backend=args.engine,
                )
        cp.cuda.get_current_stream().synchronize()

    if args.phase_ranges:
        # Installed after warmup so the priming runs stay unannotated.
        _install_phase_ranges()

    elapsed = []
    iteration_counts = []
    batch_iterations: list[list[int]] = []
    convergence = []
    for repeat in range(args.repeats):
        if native_model is not None and native_empty_state is not None:
            _restore_empty_native_model(native_model, native_empty_state)
        repeat_iterations: list[int] = []
        start = perf_counter()
        with time_range(f"profile/repeat-{repeat}", color_id=repeat % 6):
            iterations, converged = _fit(
                batches,
                dtype=args.dtype,
                penalty=args.penalty,
                max_iter=args.max_iter,
                tol=args.tol,
                annotate_batches=True,
                backend=args.engine,
                model=native_model,
                batch_iterations=repeat_iterations,
            )
            cp.cuda.get_current_stream().synchronize()
        seconds = perf_counter() - start
        elapsed.append(seconds)
        iteration_counts.append(iterations)
        batch_iterations.append(repeat_iterations)
        convergence.append(converged)
        print(
            f"repeat={repeat} elapsed={seconds:.6f}s iterations={iterations} converged={converged}"
        )

    cuda_features = None
    if native_model is not None:
        cuda_features = dict(native_model.cuda_features_)
    metadata = _metadata(
        cp, args, elapsed, iteration_counts, batch_iterations, convergence, cuda_features
    )
    if args.metadata_output is not None:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote profile metadata to {args.metadata_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
