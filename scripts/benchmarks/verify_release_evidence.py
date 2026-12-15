"""Replay a complete fixed-host comparison without timing code or a GPU.

Run as python -m scripts.benchmarks.verify_release_evidence. File prefixes
include everything before "-baseline.json", e.g. "...-native-cpu-ab-cold".
"""

from __future__ import annotations

import argparse
import itertools
import json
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


def verify(
    prefix: Path, *, backend: str, lifecycle: str, baseline_sha: str, candidate_sha: str
) -> dict:
    """Require original sample blocks, the complete matrix and unmodified default gates."""

    def artifact(part: str) -> Path:
        return prefix.with_name(f"{prefix.name}-{part}.json")

    if not baseline_sha or not candidate_sha or baseline_sha == candidate_sha:
        raise ValueError("baseline and candidate must have distinct revisions")
    plan, digest = load_plan(artifact("sample-repetitions-plan"))
    expected = set(
        itertools.product(
            PROFILES["standard"], ("float32", "float64"), ("none", "l1"), ENGINES[backend]
        )
    )
    records = []
    for variant, revision in (("baseline", baseline_sha), ("candidate", candidate_sha)):
        data = json.loads(artifact(variant).read_text(encoding="utf-8"))
        env = data["environment"]
        if env["git_revision"] != revision:
            raise ValueError(f"{variant} source revision mismatch")
        if env.get("benchmark_harness_git_revision", revision) != candidate_sha:
            raise ValueError(f"{variant} benchmark harness revision mismatch")
        args = data["arguments"]
        if data["profile"] != "standard" or args["warmup"] < 3 or args["repeats"] < 9:
            raise ValueError(f"{variant} requires the standard profile, 3 warmups and 9 pairs")
        sampling = data["interleaved_capture"]["sample_repetitions"]
        if sampling != {"policy": "frozen_plan", "harness": "candidate", "plan_sha256": digest}:
            raise ValueError(f"{variant} frozen-plan fingerprint mismatch")
        if args["sample_repetitions_plan_sha256"] != digest or plan_from_records([data]) != plan:
            raise ValueError(f"{variant} sample blocks disagree with the frozen plan")
        missing = expected.copy()
        shapes = {shape.name: shape for shape in PROFILES["standard"]}
        for case in data["cases"]:
            result = case["result"]
            shape = shapes[case["shape"]["name"]]
            if (
                case["shape"] != asdict(shape)
                or result["sample_repetitions_source"] != "plan"
                or result["lifecycle"] != lifecycle
                or result["operation"] != "partial_fit"
            ):
                raise ValueError(f"{variant} case outside the release protocol")
            missing.remove((shape, case["dtype"], case["penalty"], case["engine"]))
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
    if not gate["passed"] or gate["checked_cases"] != len(expected) // 2:
        raise ValueError("release performance gate failed or incomplete")
    return canonical


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--backend", required=True, choices=ENGINES)
    parser.add_argument("--lifecycle", required=True, choices=("cold", "steady"))
    parser.add_argument("--baseline-sha", required=True)
    parser.add_argument("--candidate-sha", required=True)
    gate = verify(**vars(parser.parse_args()))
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
