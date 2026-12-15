"""Check the profiler's estimator binding even on hosts without NVTX or a GPU."""

from __future__ import annotations

import contextlib
import sys
import unittest
from unittest import mock

import numpy as np

from renewable_huber import RenewableHuberRegressor


class PhaseRangeTests(unittest.TestCase):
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
