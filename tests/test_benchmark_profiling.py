"""Check the profiler's estimator binding even on hosts without NVTX or a GPU."""

from __future__ import annotations

import contextlib
import sys
import unittest
from unittest import mock

import numpy as np

from renewable_huber import RenewableHuberRegressor


class PhaseRangeTests(unittest.TestCase):
    def test_launcher_metadata_requires_full_sha_and_detects_revision_drift(self) -> None:
        with mock.patch.object(sys, "path", sys.path.copy()):
            from scripts.profiling import profile_cuda_update as profile

        root = profile.PROJECT_ROOT
        with mock.patch.object(profile, "_git_revision", return_value="unknown"):
            self.assertEqual(profile._checked_revision(root, "a" * 40), "a" * 40)
            with self.assertRaises(ValueError):
                profile._checked_revision(root, "abcd")
        with mock.patch.object(profile, "_git_revision", return_value="b" * 40):
            with self.assertRaisesRegex(ValueError, "source changed"):
                profile._checked_revision(root, "a" * 40)

    def test_reset_uses_one_snapshot_for_both_mirrors(self) -> None:
        with mock.patch.object(sys, "path", sys.path.copy()):
            from scripts.profiling import profile_cuda_update as profile

        model = mock.Mock()
        empty = profile.RenewableHuberState.empty(3, fit_intercept=True, xp=np, dtype=np.float64)
        profile._restore_empty_native_model(model, empty)
        restored = model._backend.restore_native_state.call_args.args[0]
        self.assertIs(restored, model._state)
        self.assertIsNot(restored, empty)
        self.assertEqual(model.n_features_in_, 3)
        self.assertEqual(model.n_samples_seen_, 0)

    def test_sync_accounting_distinguishes_legacy_restores_from_rounds(self) -> None:
        from scripts.profiling.summarize_nsys_sqlite import _round_bound

        old = {"repeats": 3, "repeat_state_reset": "restore_empty_portable_state"}
        new = {"repeats": 3, "repeat_state_reset": "restore_empty_state_outside_timing"}
        self.assertEqual(_round_bound(72, 12, 45, old), 1.0)
        self.assertEqual(_round_bound(69, 12, 45, new), 1.0)
        self.assertIsNone(_round_bound(1, 12, 45, new))

    def test_instrumented_partial_fit_keeps_all_three_bound_methods(self) -> None:
        # The CLI adds its source tree to sys.path; contain that change here.
        with mock.patch.object(sys, "path", sys.path.copy()):
            from scripts.profiling import profile_cuda_update as profile

        class Instrumented(RenewableHuberRegressor):
            pass

        profiler = mock.Mock()
        profiler.time_range.side_effect = lambda *args, **kwargs: contextlib.nullcontext()
        with (
            mock.patch.object(profile, "RenewableHuberRegressor", Instrumented),
            mock.patch.dict(sys.modules, {"cupyx": mock.Mock(), "cupyx.profiler": profiler}),
        ):
            profile._install_phase_ranges()

        X, y = profile.make_batches(samples=64, features=3, batch_size=64, dtype="float64", seed=7)[
            0
        ]
        instrumented = Instrumented(backend="numpy").partial_fit(X, y)
        reference = RenewableHuberRegressor(backend="numpy").partial_fit(X, y)
        np.testing.assert_array_equal(instrumented.predict(X), reference.predict(X))
        self.assertEqual(
            profiler.time_range.call_args_list,
            [mock.call(f"phase/{name}", color_id=6) for name in ("prepare", "update", "commit")],
        )
