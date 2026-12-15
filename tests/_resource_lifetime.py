"""Shared resource-lifetime checks for the two required native test profiles."""

from __future__ import annotations

import gc
import unittest
import weakref

import numpy as np

from renewable_huber import RenewableHuberRegressor


def check_native_release(test: unittest.TestCase, backend: str) -> None:
    """A discarded estimator must not leave a native resource cycle behind."""
    X = np.arange(96, dtype=np.float64).reshape(32, 3)
    y = X[:, 0] / 100
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(4):
            model = RenewableHuberRegressor(backend=backend).fit(X, y)
            owner = weakref.ref(model._backend)
            model.reset()
            test.assertIsNone(owner(), "reset retained a native engine")
            model.fit(X, y)
            owner = weakref.ref(model._backend)
            del model
            test.assertIsNone(owner(), "discarded estimator retained a native engine")
    finally:
        if enabled:
            gc.enable()
