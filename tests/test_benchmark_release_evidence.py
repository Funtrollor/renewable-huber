"""The fixed-work diagnostic and release replay must not manufacture a pass."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.benchmarks import audit_release_evidence as audit
from scripts.benchmarks import diagnose_gpu_affinity as gpu_affinity
from scripts.benchmarks import verify_release_evidence as evidence
from scripts.benchmarks.summarize_variance import summarize


class DiagnosticStatisticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = {
            "fields": ["round", "group", "ms", "control"],
            "rounds": 3,
            "iterations_and_final_objective": {"all": [2, 0.5], "one": [2, 0.5]},
            "blocks": [
                [0, "all", 20, 2],
                [0, "one", 10, 1],
                [1, "one", 21, 1],
                [1, "all", 30, 3],
                [2, "all", 100, 10],
                [2, "one", 20, 1],
            ],
        }

    def test_pair_by_round_not_by_time_or_input_position(self) -> None:
        self.experiment["blocks"].reverse()
        result = summarize(self.experiment)
        self.assertEqual(result["one"]["paired_median_reference_over_group"], 2)
        self.assertEqual(result["one"]["faster_rounds"], 3)
        self.assertEqual(result["one"]["relative_mad_percent"], 5)
        self.assertEqual(result["all"]["pearson_r"]["control"], 1)
        self.assertNotIn("control", result["one"]["pearson_r"])

    def test_missing_duplicate_or_invalid_observations_are_errors(self) -> None:
        for replacement in (None, [0, "one", 2, 1], [2, "one", 0, 1], [2, "one", 1, float("nan")]):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                experiment = copy.deepcopy(self.experiment)
                experiment["blocks"].pop()
                if replacement:
                    experiment["blocks"].append(replacement)
                summarize(experiment)


class GpuAffinityDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        for index, (name, dtype, penalty, reps) in enumerate(gpu_affinity.WORKLOADS):
            for r in range(8):
                for engine, mask, transport in gpu_affinity.CELLS:
                    speed = 1 if engine == "native_cuda" else 3
                    timing = (1 + r) * speed * (2 if mask == "one" else 1)
                    rows.append(
                        [
                            name,
                            dtype,
                            penalty,
                            42 + index,
                            "a" * 64,
                            reps,
                            r,
                            engine,
                            mask,
                            transport,
                            timing,
                            12,
                            0.02,
                        ]
                    )
        self.record = {
            "fields": gpu_affinity.FIELDS,
            "rounds": 8,
            "masks": {"all": [0, 1], "one": [1]},
            "observations": rows,
        }

    def test_all_comparisons_match_round_and_transport(self) -> None:
        self.record["observations"].reverse()
        result = gpu_affinity.summarize(self.record)
        self.assertEqual(len(result), 8)
        for values in result.values():
            self.assertEqual(values["cupy_over_native_all"], 3)
            self.assertEqual(values["cupy_over_native_one"], 3)
            self.assertEqual(values["ratio_one_over_all"], 1)
            self.assertEqual(values["native_cuda_one_over_all"], 2)
            self.assertEqual(values["cupy_one_over_all"], 2)

    def test_unbalanced_cells_and_different_solver_work_are_rejected(self) -> None:
        for index, new in [(4, "b" * 64), (6, 7), (10, math.inf), (11, 10), (12, 0.01)]:
            record = copy.deepcopy(self.record)
            record["observations"][0][index] = new
            with self.subTest(index=index), self.assertRaises(ValueError):
                gpu_affinity.summarize(record)
        self.record["observations"].pop()
        with self.assertRaisesRegex(ValueError, "observations"):
            gpu_affinity.summarize(self.record)


class ReleaseEvidenceTests(unittest.TestCase):
    def test_stored_digests_allow_only_declared_crlf_translation(self) -> None:
        prefix = Path("run")
        saved = b'{"stable": true}\n'
        expected = hashlib.sha256(saved).hexdigest()
        host_digest = hashlib.sha256(saved.replace(b"\n", b"\r\n")).hexdigest()
        stored = dict.fromkeys(audit.PARTS, expected)
        host = dict.fromkeys(audit.HOST_PARTS, host_digest)
        plan = "sample-repetitions-plan.json"
        host[plan] = expected
        with mock.patch.object(Path, "read_bytes", return_value=saved):
            audit.verify_digests(prefix, stored, host)
            with self.assertRaisesRegex(ValueError, "host digest"):
                audit.verify_digests(prefix, stored, {**host, plan: host_digest})
            with self.assertRaisesRegex(ValueError, "repository digest"):
                audit.verify_digests(prefix, {**stored, "gate.json": host_digest}, host)
            with self.assertRaisesRegex(ValueError, "missing or unexpected"):
                audit.verify_digests(prefix, {}, host)
            with self.assertRaisesRegex(ValueError, "invalid host SHA"):
                audit.verify_digests(prefix, stored, {**host, "rounds/08-candidate.json": "no"})
            del host["rounds/00-baseline.json"]
            with self.assertRaisesRegex(ValueError, "missing or unexpected"):
                audit.verify_digests(prefix, stored, host)

    def test_rejected_or_unexplained_records_cannot_be_promoted(self) -> None:
        for approved, passed, reason, expected in (
            (True, False, "", "approval"),
            (True, True, "missing snapshot", "approval"),
            (False, True, " ", "reason"),
        ):
            run = {
                "backend": "cuda",
                "lifecycle": "cold",
                "approved": approved,
                "passed": passed,
                "diagnostic_reason": reason,
                "prefix": "benchmarks/baselines/test",
            }
            manifest = {"schema_version": 1, "hash_algorithm": "sha256", "runs": [run]}
            with (
                self.subTest(approved=approved, passed=passed),
                mock.patch.object(Path, "read_text", return_value=json.dumps(manifest)),
                self.assertRaisesRegex(ValueError, expected),
            ):
                audit.audit()

    def test_combination_set_must_be_complete(self) -> None:
        with (
            mock.patch.object(
                Path,
                "read_text",
                return_value=json.dumps(
                    {"schema_version": 1, "hash_algorithm": "sha256", "runs": []}
                ),
            ),
            self.assertRaisesRegex(ValueError, "missing release combinations"),
        ):
            audit.audit()

    def test_valid_rejection_is_not_release_approval(self) -> None:
        with mock.patch.object(evidence, "replay", return_value={"passed": False}):
            with self.assertRaisesRegex(ValueError, "gate failed"):
                evidence.verify(
                    Path("run"),
                    backend="cpu",
                    lifecycle="steady",
                    baseline_sha="a" * 40,
                    candidate_sha="b" * 40,
                )

    def test_different_revisions_and_observed_affinity_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = dict(backend="cpu", lifecycle="cold", baseline_sha="a" * 40)
            with self.assertRaisesRegex(ValueError, "distinct revisions"):
                evidence.verify(root / "run", candidate_sha="a" * 40, **args)
            env = {"git_revision": "a" * 40, "benchmark_harness_git_revision": "b" * 40}
            for affinity in (None, [], [0, 0], [False], [1, 0], [-1]):
                with self.subTest(affinity=affinity):
                    env["process_affinity"] = affinity
                    (root / "run-baseline.json").write_text(
                        json.dumps({"environment": env}), encoding="utf-8"
                    )
                    with (
                        mock.patch.object(evidence, "load_plan", return_value=({}, "sha")),
                        self.assertRaisesRegex(ValueError, "process affinity"),
                    ):
                        evidence.verify(root / "run", candidate_sha="b" * 40, **args)


if __name__ == "__main__":
    unittest.main()
