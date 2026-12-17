"""Exercise a real checkpoint upgrade using two isolated, installed wheels.

Run the old interpreter with --write and the new one with --check against
the same temporary directory. Do not import either checkout via PYTHONPATH.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from renewable_huber import RenewableHuberRegressor, __version__


def _snapshot(model: RenewableHuberRegressor, X: np.ndarray) -> dict:
    state = model.state_dict()
    params = state.pop("config")
    # v0.7.1 predates the opt-in refinement switch.
    params.setdefault("l1_refine", False)
    state.pop("feature_names_in")  # NumPy input has no column labels.
    return dict(state, config=json.dumps(params, sort_keys=True), prediction=model.predict(X))


def _write(path: Path, dtype: str, penalty: str, intercept: bool, weighted: bool) -> None:
    rng = np.random.default_rng(104729)
    X = rng.normal(size=(224, 4)).astype(dtype)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.2 * rng.normal(size=len(X))).astype(dtype)
    y[::17] += 7
    weights = rng.integers(0, 4, size=len(X)).astype(dtype) if weighted else None
    model = RenewableHuberRegressor(
        backend="numpy", dtype=dtype, penalty=penalty, fit_intercept=intercept, max_iter=500
    )
    for batch in (slice(0, 96), slice(96, 160)):
        w = weights[batch] if weighted else None
        model.partial_fit(X[batch], y[batch], sample_weight=w)
    model.save(path / "source.npz")
    X, y = X[160:], y[160:]
    w = weights[160:] if weighted else None
    np.savez(path / "batch.npz", X=X, y=y, **({"weights": w} if weighted else {}))
    np.savez(path / "before.npz", **_snapshot(model, X))
    model.partial_fit(X, y, sample_weight=w)
    np.savez(path / "after.npz", **_snapshot(model, X))


def _check(path: Path, dtype: str) -> None:
    model = RenewableHuberRegressor.load(path / "source.npz")
    with np.load(path / "batch.npz", allow_pickle=False) as inputs:
        X = inputs["X"]
        for stage in ("before", "after"):
            if stage == "after":
                model.partial_fit(X, inputs["y"], sample_weight=inputs.get("weights"))
            actual = _snapshot(model, X)
            with np.load(path / f"{stage}.npz", allow_pickle=False) as expected:
                if set(expected.files) != set(actual):
                    raise AssertionError(f"state keys changed for {path.name}")
                for key, value in actual.items():
                    context = f"{path.name} {stage} {key}"
                    reference = expected[key]
                    if reference.dtype.kind != "f":
                        np.testing.assert_array_equal(value, reference, err_msg=context)
                        continue
                    if np.asarray(value).dtype != reference.dtype:
                        raise AssertionError(f"dtype changed for {context}")
                    if not np.isfinite(value).all():
                        raise AssertionError(f"non-finite values for {context}")
                    tol = 0 if stage == "before" else (1e-5 if dtype == "float32" else 1e-10)
                    np.testing.assert_allclose(
                        value, reference, rtol=tol, atol=tol, err_msg=context, equal_nan=False
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--expect-version", required=True)
    args = parser.parse_args()
    if __version__ != args.expect_version:
        raise RuntimeError(f"wanted {args.expect_version}, imported {__version__}")
    root = args.write or args.check
    if args.write:
        root.mkdir(parents=True, exist_ok=False)
    count = 0
    for dtype, penalty, intercept, weighted in itertools.product(
        ("float32", "float64"), ("none", "l1"), (False, True), (False, True)
    ):
        path = root / f"{dtype}-{penalty}-intercept{int(intercept)}-weighted{int(weighted)}"
        if args.write:
            path.mkdir()
            _write(path, dtype, penalty, intercept, weighted)
        else:
            _check(path, dtype)
        count += 1
    print(
        f"{__version__}, NumPy {np.__version__}: {count} cases {'written' if args.write else 'OK'}"
    )


if __name__ == "__main__":
    main()
