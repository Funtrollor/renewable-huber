"""Transactional overflow check shared by the required backend profiles."""

from __future__ import annotations

import unittest

import numpy as np

from renewable_huber import RenewableHuberRegressor, ValidationError


def check_gram_overflow(test: unittest.TestCase, backend: str) -> None:
    # Zero loss and finite inputs; only the *final* Gram becomes infinite.
    model = RenewableHuberRegressor(backend=backend, penalty="l1", fit_intercept=False)
    model.partial_fit([[1.0], [2.0]], [0.0, 0.0])
    before = model.diagnostics_
    error = RuntimeError if backend.startswith("native_") else ValidationError
    with np.errstate(over="ignore"), test.assertRaisesRegex(error, "non-finite"):
        model.partial_fit([[1e200]], [0.0])
    test.assertEqual(model.n_samples_seen_, 2)
    test.assertEqual(model.diagnostics_, before)
    np.testing.assert_array_equal(model.state_dict()["information"], [[5.0]])
    model.partial_fit([[2.0]], [0.0])
    test.assertEqual(model.n_samples_seen_, 3)
    np.testing.assert_array_equal(model.state_dict()["information"], [[9.0]])
