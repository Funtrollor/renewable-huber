"""Audit the 1.0 fixed-host evidence set; never turn a rejection into approval.

Run as python -m scripts.benchmarks.audit_release_evidence from the repository.
The exit status confirms integrity, not performance. The strict per-capture
command verify_release_evidence separately requires a passing timing gate.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path
from statistics import median

from .verify_release_evidence import ENGINES, replay

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path("benchmarks/diagnostics/v100/manifest.json")
PARTS = {"baseline.json", "candidate.json", "gate.json", "sample-repetitions-plan.json"}
HOST_PARTS = (
    PARTS
    | {"calibration/baseline.json", "calibration/candidate.json"}
    | {f"rounds/{n:02}-{side}.json" for n in range(9) for side in ("baseline", "candidate")}
)


def verify_digests(prefix: Path, stored: dict[str, str], host: dict[str, str]) -> None:
    """Only the Windows text-mode LF -> CRLF translation may explain a byte difference."""
    if set(stored) != PARTS or set(host) != HOST_PARTS:
        raise ValueError(f"missing or unexpected parts for {prefix}")
    if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in host.values()):
        raise ValueError(f"invalid host SHA-256 for {prefix}")
    for name, expected in stored.items():
        path = prefix.with_name(f"{prefix.name}-{name}")
        data = path.read_bytes()
        if b"\r" in data or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"repository digest mismatch: {path}")
        if name != "sample-repetitions-plan.json":
            data = data.replace(b"\n", b"\r\n")
        if hashlib.sha256(data).hexdigest() != host.get(name):
            raise ValueError(f"host digest mismatch: {path}")


def _time_drift(path: Path) -> None:
    """Descriptive only: compare disjoint thirds, with no change to the gate."""
    record = json.loads(path.read_text(encoding="utf-8"))
    groups = {}
    for case in record["cases"]:
        times = case["result"]["seconds"]
        third = len(times) // 3
        ratio = median(times[:third]) / median(times[-third:])
        groups.setdefault(case["engine"], []).append(ratio)
    for engine, ratios in sorted(groups.items()):
        print(
            f"  {engine}: median first/last third {median(ratios):.3f}, "
            f"{sum(x > 1 for x in ratios)}/{len(ratios)} lower in last third"
        )


def audit(root: Path = ROOT) -> None:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or manifest["hash_algorithm"] != "sha256":
        raise ValueError("unknown release evidence schema or digest")
    expected = set(itertools.product(ENGINES, ("cold", "steady")))
    for run in manifest["runs"]:
        key = run["backend"], run["lifecycle"]
        if key not in expected:
            raise ValueError(f"duplicate or unknown release combination: {key}")
        expected.remove(key)
        prefix = Path(run["prefix"])
        # A complete timing pass is necessary but not sufficient for promotion.
        # Host context (e.g. a missing post-run snapshot) is a separate requirement.
        if type(run["approved"]) is not bool or (
            run["approved"] and (not run["passed"] or run.get("diagnostic_reason"))
        ):
            raise ValueError(f"invalid baseline approval: {prefix}")
        if not run["approved"] and not run.get("diagnostic_reason", "").strip():
            raise ValueError(f"missing reason for diagnostic-only status: {prefix}")
        parent = Path("benchmarks/baselines") if run["approved"] else MANIFEST.parent
        if prefix.parent != parent:
            raise ValueError(f"unexpected storage location for {prefix}")
        verify_digests(root / prefix, run["stored_sha256"], run["host_sha256"])
        gate = replay(
            root / prefix,
            backend=key[0],
            lifecycle=key[1],
            baseline_sha=manifest["baseline_sha"],
            candidate_sha=manifest["candidate_sha"],
        )
        if gate["passed"] is not run["passed"] or gate["checked_cases"] != run["checked_cases"]:
            raise ValueError(f"gate status differs from manifest: {prefix}")
        count = sum(check["passed"] for check in gate["checks"])
        status = "PASS" if gate["passed"] else "FAIL"
        if not run["approved"]:
            status += " (diagnostic only)"
        print(f"{prefix}: hashes and replay match; gate {status}, {count}/{gate['checked_cases']}")
        for side in ("baseline", "candidate"):
            print(f"  {side}:")
            _time_drift(root / prefix.with_name(f"{prefix.name}-{side}.json"))
    if expected:
        raise ValueError(f"missing release combinations: {sorted(expected)}")


if __name__ == "__main__":
    audit()
