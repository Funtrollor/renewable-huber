"""A BLAS-only control. No renewable_huber, datasets or estimator calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import ThreadpoolController


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", nargs="+", type=int, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[91, 255, 256, 257])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--solves", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite a diagnostic")
    if min(*args.threads, args.rounds, args.solves) < 1:
        parser.error("counts must be positive")
    if min(args.sizes) < 1 or max(args.sizes) > 257:
        parser.error("sizes must be between 1 and 257")
    if any(len(items) != len(set(items)) for items in (args.threads, args.sizes)):
        parser.error("sizes and thread counts must not contain duplicates")
    if "renewable_huber" in sys.modules:
        raise RuntimeError("run this file directly in an isolated interpreter")
    rng = np.random.default_rng(44)
    pool = ThreadpoolController().select(user_api="blas")
    fields = ("internal_api", "version", "threading_layer", "num_threads", "architecture")
    info = [{k: p.get(k) for k in fields} for p in pool.info()]
    if not info:
        raise RuntimeError("no controllable BLAS pool")
    work = {}
    with pool.limit(limits=1):
        x = rng.normal(size=(4096, 257))
        a = x.T @ x / len(x) + np.eye(257)
        b = rng.normal(size=257)
        for n in args.sizes:
            matrix = a[:n, :n].copy()
            target = b[:n].copy()
            work[n] = (matrix, target, np.linalg.solve(matrix, target))
    rows = []
    for r in range(args.rounds):
        offset = (r // 2) % len(args.threads)
        order = args.threads[offset:] + args.threads[:offset]
        for count in order[::-1] if r % 2 else order:
            with pool.limit(limits=count):
                if any(p["num_threads"] != count for p in pool.info()):
                    raise RuntimeError(f"BLAS pool ignored thread limit {count}")
                for n in list(work)[::-1] if r % 2 else list(work):
                    mat, target, reference = work[n]
                    np.linalg.solve(mat, target)
                    start = perf_counter_ns()
                    for _ in range(args.solves):
                        answer = np.linalg.solve(mat, target)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    np.testing.assert_allclose(answer, reference, rtol=1e-11, atol=1e-12)
                    rows.append([r, count, n, elapsed / args.solves])
    result = {
        "schema": "renewable-huber-solve-control-v1",
        "numpy": np.__version__,
        "blas": info,
        "seed": 44,
        "rounds": args.rounds,
        "solves_per_block": args.solves,
        "data_sha256": hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
        "fields": ["round", "blas_threads", "size", "ms_per_solve"],
        "rows": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")
    for n in work:
        for count in args.threads:
            times = [ms for _, t, p, ms in rows if t == count and p == n]
            m = statistics.median(times)
            mad = statistics.median(abs(x / m - 1) for x in times)
            print(f"{n} {count}: median {m:.4f} ms, MAD {mad:.2%}, max {max(times):.4f} ms")


if __name__ == "__main__":
    main()
