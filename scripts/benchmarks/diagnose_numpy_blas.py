"""Locate variance in the wide, unpenalized NumPy reference.

Diagnostic only, not a performance gate. Run in a dedicated Python process
with threadpoolctl installed. All BLAS limits and timing hooks are scoped
to this process and restored; the estimator never changes its user's BLAS.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from .shape_sweep.environment import _git_revision, _process_affinity
from .shape_sweep.shapes import PROFILES, _dataset_checksum, make_batches
from .shape_sweep.source_root import assert_measuring, put_source_on_path

put_source_on_path()
import renewable_huber  # noqa: E402
from renewable_huber.backends.numpy_backend import NumPyBackend  # noqa: E402
from renewable_huber.core import update  # noqa: E402

from .shape_sweep.timing import _new_model, _release_cold_cache, _run_operation  # noqa: E402


@contextmanager
def _timing(owner, attribute, samples):
    original = getattr(owner, attribute)

    def timed(*args, **kwargs):
        start = perf_counter_ns()
        answer = original(*args, **kwargs)
        samples.append(perf_counter_ns() - start)
        return answer

    with patch.object(owner, attribute, timed):
        yield


def _observe(batches, dtype, backend):
    solve, gram = [], []
    with (
        _timing(NumPyBackend, "solve", solve),
        _timing(update, "_weighted_gram", gram),
    ):
        start = perf_counter_ns()
        model = _new_model(
            backend=backend, device="cpu", dtype=dtype, penalty="none", max_iter=100, tol=1e-6
        )
        iterations, converged, objective = _run_operation(
            model, batches, batches[0], operation="partial_fit"
        )
        wall = perf_counter_ns() - start
        _release_cold_cache(model)
    if not converged:
        raise ValueError("non-converged stream")
    if backend == "numpy" and (len(solve) != iterations or len(gram) != iterations + len(batches)):
        raise ValueError("instrumented phases no longer cover the Newton solver")
    return {
        "wall_ms": wall / 1e6,
        "solve_ms": sum(solve) / 1e6,
        "gram_ms": sum(gram) / 1e6,
        "other_ms": (wall - sum(solve) - sum(gram)) / 1e6,
        "iterations": iterations,
        "final_objective": objective,
    }


def _order(labels, index):
    offset = (index // 2) % len(labels)
    order = labels[offset:] + labels[:offset]
    return order[::-1] if index % 2 else order


def _summary(rows):
    result = {}
    for key in dict.fromkeys(row["group"] for row in rows):
        selected = [row for row in rows if row["group"] == key]
        wall = [row["wall_ms"] for row in selected]
        median = statistics.median(wall)
        result[key] = {
            phase: statistics.median(row[phase] for row in selected)
            for phase in ("wall_ms", "solve_ms", "gram_ms", "other_ms")
        }
        result[key]["relative_mad"] = statistics.median(abs(x / median - 1) for x in wall)
        result[key]["iterations"] = sorted({row["iterations"] for row in selected})
        result[key]["objective_span"] = max(row["final_objective"] for row in selected) - min(
            row["final_objective"] for row in selected
        )
    return result


def run(dtype, limits, rounds, repeats, include_native):
    from threadpoolctl import ThreadpoolController

    assert_measuring(renewable_huber.__file__)
    shape = next(shape for shape in PROFILES["standard"] if shape.name == "wide")
    seed = 42 + PROFILES["standard"].index(shape)
    batches = make_batches(shape, seed=seed, dtype=dtype)
    pool = ThreadpoolController().select(user_api="blas")
    fields = ("internal_api", "version", "threading_layer", "num_threads", "architecture")
    info = [{k: p.get(k) for k in fields} for p in pool.info()]
    if not info:
        raise RuntimeError("no controllable BLAS pool")
    variants = {f"numpy-{n}": ("numpy", n) for n in limits}
    if include_native:
        variants["native-global"] = ("native_cpu", None)
    rows = []
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for index in range(-1, rounds):
            for label in _order(list(variants), max(0, index)):
                backend, limit = variants[label]
                with pool.limit(limits=limit):
                    if limit is not None and any(p["num_threads"] != limit for p in pool.info()):
                        raise RuntimeError(f"BLAS pool ignored limit {limit}")
                    for _ in range(3 if index < 0 else 1):
                        _observe(batches, dtype, backend)
                    if index < 0:
                        continue
                    samples = [_observe(batches, dtype, backend) for _ in range(repeats)]
                    if len({(s["iterations"], s["final_objective"]) for s in samples}) != 1:
                        raise ValueError(f"inconsistent optimization within a {label} block")
                    rows.append(
                        {
                            "round": index,
                            "group": label,
                            "iterations": samples[0]["iterations"],
                            "final_objective": samples[0]["final_objective"],
                            **{
                                key: statistics.mean(s[key] for s in samples)
                                for key in ("wall_ms", "solve_ms", "gram_ms", "other_ms")
                            },
                        }
                    )
    finally:
        if was_enabled:
            gc.enable()
    return {
        "schema": "renewable-huber-blas-diagnostic-v1",
        "git_revision": _git_revision(),
        "numpy": np.__version__,
        "process_affinity": _process_affinity(),
        "initial_blas_pools": info,
        "dataset_sha256": _dataset_checksum(batches),
        "dtype": dtype,
        "seed": seed,
        "rounds": rounds,
        "operations_per_block": repeats,
        "summary": _summary(rows),
        "blocks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float32", "float64"), required=True)
    parser.add_argument("--blas-threads", nargs="+", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--include-native", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    limits = args.blas_threads
    if min(*limits, args.repeats, args.rounds) < 1 or len(set(limits)) != len(limits):
        parser.error("require positive sizes and distinct BLAS limits")
    if args.output.exists():
        parser.error("refusing to overwrite an existing diagnostic")
    data = run(args.dtype, limits, args.rounds, args.repeats, args.include_native)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(data["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
