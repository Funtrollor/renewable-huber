"""Measure host-affinity sensitivity, not a release timing gate.

Run in a dedicated process with CuPy, psutil and the native CUDA wheel.
Affinity changes only in that process. No model is shared across blocks.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median

from .shape_sweep.environment import _git_revision, _process_affinity
from .shape_sweep.shapes import PROFILES, _dataset_checksum, make_batches
from .shape_sweep.source_root import assert_measuring, put_source_on_path

# Keep three fixed shapes and the streaming L1 case separate. Repetitions are
# the same for all eight cells of each round, not calibrated per engine.
WORKLOADS = (
    ("latency", "float32", "none", 64),
    ("reference", "float32", "none", 24),
    ("wide", "float64", "none", 12),
    ("streaming", "float32", "l1", 12),
)
CELLS = tuple(itertools.product(("native_cuda", "cupy"), ("all", "one"), ("host", "device")))
FIELDS = [
    "shape",
    "dtype",
    "penalty",
    "seed",
    "sha256",
    "reps",
    "round",
    "engine",
    "mask",
    "transport",
    "ms",
    "iterations",
    "final_objective",
]


def _measure_shape(workload, *, rounds, lifecycle, process, masks):
    import cupy as cp
    import numpy as np

    from .shape_sweep.timing import _benchmark_engine

    name, dtype, penalty, repetitions = workload
    index, shape = next((i, s) for i, s in enumerate(PROFILES["standard"]) if s.name == name)
    seed = 42 + index
    host = make_batches(shape, seed=seed, dtype=dtype)
    digest = _dataset_checksum(host)
    device = [(cp.asarray(x), cp.asarray(y)) for x, y in host]
    sync = cp.cuda.get_current_stream().synchronize
    sync()

    def measure(engine, mask, transport, repeat):
        process.cpu_affinity(masks[mask])
        if _process_affinity() != masks[mask]:
            raise RuntimeError("process affinity not applied")
        cpu = transport == "host"
        result = _benchmark_engine(
            host if cpu else device,
            xp=np if cpu else cp,
            backend=engine,
            device="cuda",
            dtype=dtype,
            penalty=penalty,
            lifecycle=lifecycle,
            operation="partial_fit",
            input_location=transport,
            includes_input_transfer=cpu,
            warmup=3,
            repeats=1,
            max_iter=100,
            tol=1e-6,
            synchronize=sync,
            sample_repetitions=repeat,
            max_sample_repetitions=max(64, repeat),
        )
        if not result["all_batches_converged"]:
            raise ValueError("unconverged operation")
        return result

    for cell in CELLS:
        measure(*cell, 1)
    for r in range(rounds):
        # Each cell occurs in each ordinal position once per eight rounds.
        offset = 3 * r % len(CELLS)
        for cell in CELLS[offset:] + CELLS[:offset]:
            result = measure(*cell, repetitions)
            yield [
                name,
                dtype,
                penalty,
                seed,
                digest,
                repetitions,
                r,
                *cell,
                1000 * result["median_seconds"],
                result["median_iterations"],
                result["median_final_objective"],
            ]


def capture(processor: int, lifecycle: str, rounds: int) -> dict:
    import cupy as cp
    import numpy as np
    import psutil

    put_source_on_path()
    import renewable_huber

    assert_measuring(renewable_huber.__file__)
    proc = psutil.Process()
    original = sorted(proc.cpu_affinity())
    if processor not in original or len(original) < 2:
        raise ValueError("need two or more allowed processors including the selected one")
    masks = {"all": original, "one": [processor]}
    rows = []
    try:
        for workload in WORKLOADS:
            proc.cpu_affinity(original)
            rows.extend(
                _measure_shape(
                    workload, rounds=rounds, lifecycle=lifecycle, process=proc, masks=masks
                )
            )
            print(workload[0], "complete", flush=True)
    finally:
        proc.cpu_affinity(original)
    return {
        "git_revision": _git_revision(),
        "cupy": cp.__version__,
        "lifecycle": lifecycle,
        "numpy": np.__version__,
        "masks": masks,
        "rounds": rounds,
        "fields": FIELDS,
        "observations": rows,
    }


def summarize(record: dict) -> dict:
    """Check a balanced contrast; compare paired times, never sorted samples."""
    count = record["rounds"]
    masks = record["masks"]
    if (
        record["fields"] != FIELDS
        or count < 8
        or count % 8
        or len(masks["one"]) != 1
        or len(masks["all"]) < 2
        or masks["one"][0] not in masks["all"]
    ):
        raise ValueError("expected complete eight-round cycles and nested masks")
    workloads = {row[0]: row for row in WORKLOADS}
    seeds = {shape.name: 42 + i for i, shape in enumerate(PROFILES["standard"])}
    digests, work, values = {}, {}, {}
    for row in record["observations"]:
        name, dtype, penalty, seed, digest, reps, r, engine, mask, transport, ms, iters, obj = row
        key = name, engine, mask, transport, r
        if (
            key in values
            or workloads.get(name) != (name, dtype, penalty, reps)
            or seed != seeds[name]
            or digests.setdefault(name, digest) != digest
            or (engine, mask, transport) not in CELLS
            or type(r) is not int
            or not 0 <= r < count
            or not math.isfinite(ms)
            or ms <= 0
            or not math.isfinite(obj)
            or not math.isfinite(iters)
            or iters <= 0
        ):
            raise ValueError(f"invalid or duplicate cell: {key}")
        if work.setdefault((name, engine, transport), (iters, obj)) != (iters, obj):
            raise ValueError(f"solver work changed within a cell: {key}")
        values[key] = ms
    expected = len(workloads) * len(CELLS) * count
    if len(values) != expected:
        raise ValueError(f"expected {expected} distinct observations")

    def ratios(name, transport, a, b):
        return [
            values[(name, *a, transport, r)] / values[(name, *b, transport, r)]
            for r in range(count)
        ]

    result = {}
    for name, transport in itertools.product(workloads, ("host", "device")):
        free = ratios(name, transport, ("cupy", "all"), ("native_cuda", "all"))
        fixed = ratios(name, transport, ("cupy", "one"), ("native_cuda", "one"))
        result[f"{name}/{transport}"] = {
            "cupy_over_native_all": median(free),
            "cupy_over_native_one": median(fixed),
            "ratio_one_over_all": median(b / a for a, b in zip(free, fixed, strict=True)),
            **{
                f"{engine}_one_over_all": median(
                    ratios(name, transport, (engine, "one"), (engine, "all"))
                )
                for engine in ("native_cuda", "cupy")
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--summarize", type=Path)
    parser.add_argument("--processor", type=int)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--lifecycle", choices=["cold", "steady"], default="cold")
    args = parser.parse_args()
    if args.summarize:
        record = json.loads(args.summarize.read_text(encoding="utf-8"))
    else:
        if args.processor is None or args.rounds < 8 or args.rounds % 8:
            parser.error("capture requires --processor and a positive multiple of 8 rounds")
        if args.output.exists():
            parser.error("refusing to overwrite previous evidence")
        record = capture(args.processor, args.lifecycle, args.rounds)
        encoded = json.dumps(record, allow_nan=False, indent=2)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(encoded + "\n")
    print(json.dumps(summarize(record), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
