"""Replay a complete fixed-host comparison without timing code or a GPU.

Run as python -m scripts.benchmarks.verify_release_evidence. File prefixes
include everything before "-baseline.json", e.g. "...-native-cpu-ab-cold".
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .interleaved_regression import compare_interleaved_records, report
from .performance_policy import NATIVE_ENGINES
from .shape_sweep.sampling_plan import load_plan, plan_from_records
from .shape_sweep.shapes import PROFILES

ENGINES = {
    "cpu": ("rust_native_cpu", "numpy_cpu"),
    "cuda": (
        "native_cuda_host_input",
        "cupy_cuda_host_input",
        "native_cuda_device_input",
        "cupy_cuda_device_input",
    ),
}


def replay(
    prefix: Path, *, backend: str, lifecycle: str, baseline_sha: str, candidate_sha: str
) -> dict:
    """Require original sample blocks, the complete matrix and unmodified default gates."""

    def artifact(part: str) -> Path:
        return prefix.with_name(f"{prefix.name}-{part}.json")

    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (baseline_sha, candidate_sha)):
        raise ValueError("provide full Git commit hashes")
    if baseline_sha == candidate_sha:
        raise ValueError("baseline and candidate must have distinct revisions")
    plan, plan_digest = load_plan(artifact("sample-repetitions-plan"))
    expected = set(
        itertools.product(
            PROFILES["standard"], ("float32", "float64"), ("none", "l1"), ENGINES[backend]
        )
    )
    records = []
    datasets: dict[tuple[str, str], str] = {}
    for variant, revision in (("baseline", baseline_sha), ("candidate", candidate_sha)):
        data = json.loads(artifact(variant).read_text(encoding="utf-8"))
        env = data["environment"]
        if env["git_revision"] != revision:
            raise ValueError(f"{variant} source revision mismatch")
        if env.get("benchmark_harness_git_revision", revision) != candidate_sha:
            raise ValueError(f"{variant} benchmark harness revision mismatch")
        affinity = env.get("process_affinity")
        if (
            not isinstance(affinity, list)
            or not affinity
            or not all(type(index) is int and index >= 0 for index in affinity)
            or affinity != sorted(set(affinity))
        ):
            raise ValueError(f"{variant} requires a recorded process affinity mask")
        args = data["arguments"]
        if data["profile"] != "standard" or args["warmup"] < 3 or args["repeats"] < 9:
            raise ValueError(f"{variant} requires the standard profile, 3 warmups and 9 pairs")
        if (
            args["repeats"] != data["interleaved_capture"]["rounds"]
            or args["seed"] != 42
            or args["max_iter"] != 100
            or args["tol"] != 1e-6
            or args["lifecycle"] != [lifecycle]
            or args["operation"] != ["partial_fit"]
            or data.get("skipped")
        ):
            raise ValueError(f"{variant} arguments outside the release protocol")
        sampling = data["interleaved_capture"]["sample_repetitions"]
        if sampling != {
            "policy": "frozen_plan",
            "harness": "candidate",
            "plan_sha256": plan_digest,
        }:
            raise ValueError(f"{variant} frozen-plan fingerprint mismatch")
        if (
            args["sample_repetitions_plan_sha256"] != plan_digest
            or plan_from_records([data]) != plan
        ):
            raise ValueError(f"{variant} sample blocks disagree with the frozen plan")
        missing = expected.copy()
        shapes = {shape.name: shape for shape in PROFILES["standard"]}
        for case in data["cases"]:
            result = case["result"]
            shape = shapes[case["shape"]["name"]]
            dataset = (shape.name, case["dtype"])
            digest = case["dataset_sha256"]
            if (
                not re.fullmatch(r"[0-9a-f]{64}", digest)
                or datasets.setdefault(dataset, digest) != digest
            ):
                raise ValueError(f"{variant} different data for the same shape and dtype")
            if (
                case["shape"] != asdict(shape)
                or case["dataset_seed"] != 42 + PROFILES["standard"].index(shape)
                or case["max_iter"] != args["max_iter"]
                or case["tol"] != args["tol"]
                or result["sample_repetitions_source"] != "plan"
                or result["workload_batch_count"]
                != (shape.samples + shape.batch_size - 1) // shape.batch_size
                or result["engine_prime_runs"] != int(lifecycle == "steady")
                or result["model_reused"] is not (lifecycle == "steady")
                or result["device_preload_timed"] is not False
                or result.get("includes_engine_destruction") is not False
                or (lifecycle == "cold" and result.get("releases_backend_cache") is not True)
                or result.get("gc_disabled_during_timing") is not True
                or result.get("gc_collected_before_sample") is not True
                or result["sample_aggregation"] != "arithmetic_mean"
                or result["minimum_sample_seconds"] != args["minimum_sample_seconds"]
                or result["sample_repetitions"] > args["max_sample_repetitions"]
                or len(result.get("final_objectives", [])) != args["repeats"]
                or len(result.get("iterations", [])) != args["repeats"]
                or len(result["seconds"]) != args["repeats"]
                or result["median_seconds"] != median(result["seconds"])
                or result["minimum_seconds"] != min(result["seconds"])
                or result["maximum_seconds"] != max(result["seconds"])
                or result["lifecycle"] != lifecycle
                or result["operation"] != "partial_fit"
            ):
                raise ValueError(f"{variant} case outside the release protocol")
            key = (shape, case["dtype"], case["penalty"], case["engine"])
            if key not in missing:
                raise ValueError(f"{variant} unexpected or repeated case {key}")
            missing.remove(key)
        if missing:
            raise ValueError(f"{variant} missing {len(missing)} required cases")
        records.append(data)

    baseline, candidate = records
    checks = compare_interleaved_records(
        baseline, candidate, engines=NATIVE_ENGINES, iteration_policy="relative"
    )
    gate = report(
        checks,
        baseline=baseline,
        candidate=candidate,
        allow_native_version_change=False,
        iteration_policy="relative",
    )
    # The in-memory dataclasses use tuples for reasons, JSON uses arrays.
    canonical = json.loads(json.dumps(gate, allow_nan=False))
    if canonical != json.loads(artifact("gate").read_text(encoding="utf-8")):
        raise ValueError("stored gate differs from recomputation")
    if gate["checked_cases"] != len(expected) // 2:
        raise ValueError("release performance gate incomplete")
    return canonical


def verify(
    prefix: Path, *, backend: str, lifecycle: str, baseline_sha: str, candidate_sha: str
) -> dict:
    """Fail closed on a valid but rejected capture."""
    gate = replay(
        prefix,
        backend=backend,
        lifecycle=lifecycle,
        baseline_sha=baseline_sha,
        candidate_sha=candidate_sha,
    )
    if not gate["passed"]:
        raise ValueError("release performance gate failed")
    return gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--backend", required=True, choices=ENGINES)
    parser.add_argument("--lifecycle", required=True, choices=("cold", "steady"))
    parser.add_argument("--baseline-sha", required=True)
    parser.add_argument("--candidate-sha", required=True)
    gate = replay(**vars(parser.parse_args()))
    if not gate["passed"]:
        for check in gate["checks"]:
            if not check["passed"]:
                key = check["key"]
                print(
                    key["engine"],
                    key["shape_name"],
                    key["dtype"],
                    key["penalty"],
                    "; ".join(check["reasons"]),
                )
        raise SystemExit("Stored report reproduced: FAIL (not an approved baseline)")
    for engine in sorted({check["key"]["engine"] for check in gate["checks"]}):
        checks = [check for check in gate["checks"] if check["key"]["engine"] == engine]
        factors = [1 / check["fixed_runner"]["competitor_ratio"] for check in checks]
        paired = [1 / check["paired_median_slowdown"] for check in checks]
        print(
            f"{engine}: {len(checks)} passed; matched competitor/native "
            f"{min(factors):.2f}-{max(factors):.2f}x (median {median(factors):.2f}x); "
            f"paired baseline/native median {median(paired):.2f}x"
        )


if __name__ == "__main__":
    main()
