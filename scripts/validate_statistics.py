"""Release validation independent of the estimator's loss and solver code.

Run from an environment containing the candidate package, SciPy and sklearn.
No network or datasets on disk are required. Results are aggregate values only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.datasets import load_diabetes

from renewable_huber import RenewableHuberRegressor, __version__

SEED = 104729


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def oracle_case(backend: str, penalty: str, intercept: bool) -> dict[str, Any]:
    """Minimize each convex surrogate with a separate bound-constrained solver.

    For L1, parameterize each slope as u-v with u,v>=0; the intercept remains
    unbounded. No soft-threshold, Newton, Huber or curvature helper is shared
    with the package under test. Rebuild the history from the optimized values.
    """
    rng = np.random.default_rng(SEED)
    p = 5
    width = p + int(intercept)
    tau = 1.25
    model = RenewableHuberRegressor(
        backend=backend,
        dtype="float64",
        penalty=penalty,
        fit_intercept=intercept,
        tau=tau,
        lambda_scale=0.5,
        l1_refine=penalty == "l1",
        tol=1e-9,
        max_iter=500,
    )
    previous = np.zeros(width)
    info = np.zeros((width, width))
    mass = previous_lambda = 0.0
    errors: list[tuple[float, float, float, float]] = []
    for index in range(5):
        X = rng.normal(size=(192, p))
        target = X @ np.array([1.7, -0.8, 0, 0.4, 0]) + rng.normal(0, 0.3, len(X))
        target[::9] += rng.choice([-20, 20], size=len(target[::9]))
        if intercept:
            target += 0.75
        weights = rng.integers(0, 5, size=len(X)).astype(float)
        A = np.column_stack([X, np.ones(len(X))]) if intercept else X
        total = mass + weights.sum()
        lam = 0.5 * tau * math.sqrt(math.log(p) / total) if penalty == "l1" else 0.0
        history = np.zeros(width)
        history[:p] = mass * previous_lambda * np.sign(previous[:p])
        if penalty == "l1":
            transform = np.column_stack([np.eye(width), -np.eye(width)[:, :p]])
            bounds = [(0, None)] * p + [(None, None)] * int(intercept) + [(0, None)] * p
            costs = np.array([lam] * p + [0.0] * int(intercept) + [lam] * p)
        else:
            transform = np.eye(width)
            bounds = [(None, None)] * width
            costs = np.zeros(width)

        def loss_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            beta = transform @ z
            change = beta - previous
            residual = target - A @ beta
            clipped = np.clip(residual, -tau, tau)
            # Huber(r) = r*clip(r) - clip(r)^2/2
            loss = weights @ (clipped * (residual - clipped / 2))
            loss += (0.5 * info @ change - history) @ change
            gradient = (info @ change - history - A.T @ (weights * clipped)) / total
            return float(loss / total + costs @ z), transform.T @ gradient + costs

        result = minimize(
            loss_grad,
            np.zeros(len(costs)),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1000},
        )
        _require(result.success, str(result.message))
        optimum = transform @ result.x
        model.partial_fit(X, target, sample_weight=weights)
        snapshot = model.state_dict()
        beta = np.asarray(snapshot["coefficients"])
        h = min(tau, 1 / (math.sqrt(total) * math.log(p)))
        curvature = np.clip((tau + h - np.abs(target - A @ optimum)) / (2 * h), 0, 1)
        info_error = (
            np.max(
                np.abs(
                    snapshot["information"] - (info + A.T @ ((weights * curvature)[:, None] * A))
                )
            )
            / total
        )
        gradient = (
            info @ (beta - previous)
            - history
            - A.T @ (weights * np.clip(target - A @ beta, -tau, tau))
        ) / total
        # Distance to zero in the subdifferential, allowing the full interval at zero.
        kkt = np.abs(gradient)
        kkt[:p] = np.where(
            beta[:p] == 0,
            np.maximum(kkt[:p] - lam, 0),
            np.abs(gradient[:p] + lam * np.sign(beta[:p])),
        )
        errors.append(
            (
                float(np.max(np.abs(beta - optimum))),
                float(info_error),
                abs(model.diagnostics_.objective - result.fun),
                float(np.max(kkt)),
            )
        )
        _require(model.diagnostics_.converged, f"unconverged {backend}/{penalty}/{index}")
        _require(snapshot["weight_sum"] == total, "frequency mass changed")
        info += A.T @ ((weights * curvature)[:, None] * A)
        previous, previous_lambda, mass = optimum, lam, total
    maxima = np.max(errors, axis=0)
    _require(bool(np.all(maxima <= [2e-5, 2e-5, 1e-8, 1e-5])), f"oracle errors: {maxima}")
    return {
        "penalty": penalty,
        "intercept": intercept,
        "batches": len(errors),
        **dict(
            zip(
                ("coef_abs", "information_abs_per_weight", "objective_abs", "kkt_inf"),
                maxima.tolist(),
                strict=True,
            )
        ),
    }


def contamination(backend: str, trials: int) -> list[dict[str, Any]]:
    """Compare estimation error to least squares on the same seeded samples."""
    results = []
    for rate in (0, 0.05, 0.15, 0.30):
        errors = []
        for trial in range(trials):
            rng = np.random.default_rng(SEED + trial)
            X = rng.standard_normal((512, 6))
            signal = np.array([1.5, -2, 0, 0.5, -0.8, 0.25, 0.2])
            design = np.column_stack((X, np.ones(len(X))))
            y = design @ signal + rng.normal(0, 0.3, len(X))
            outliers = rng.permutation(len(X))[: int(rate * len(X))]
            y[outliers] += rng.choice([-25.0, 25.0], len(outliers))
            robust = RenewableHuberRegressor(backend=backend).fit(X, y)
            ols = np.linalg.lstsq(design, y, rcond=None)[0]
            errors.append(
                (
                    np.linalg.norm(robust.state_dict()["coefficients"] - signal),
                    np.linalg.norm(ols - signal),
                )
            )
        medians = np.median(errors, axis=0)
        results.append(
            {
                "outlier_fraction": rate,
                "trials": trials,
                "median_l2_huber": float(medians[0]),
                "median_l2_ols": float(medians[1]),
            }
        )
    return results


def checkpoint_soak(backend: str, batches: int) -> dict[str, Any]:
    """Resume halfway, then compare to a separate uninterrupted estimator."""
    ref = RenewableHuberRegressor(backend=backend)
    restored = RenewableHuberRegressor(backend=backend)
    rng = np.random.default_rng(SEED)
    worst = 0.0
    unconverged = 0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "stream.npz"
        for index in range(batches):
            X = rng.normal(size=(16, 3))
            y = X @ np.array([0.3, 0.1, -1.5]) + 0.1 * rng.standard_normal(16)
            weights = np.arange(16) % 4
            if index == batches // 2:
                restored.save(path)
                restored = RenewableHuberRegressor.load(path)
            ref.partial_fit(X, y, sample_weight=weights)
            restored.partial_fit(X, y, sample_weight=weights)
            unconverged += int(not restored.diagnostics_.converged)
            if index in (batches // 2, batches - 1):
                for name in ("coefficients", "information"):
                    a, b = ref.state_dict()[name], restored.state_dict()[name]
                    drift = float(np.max(np.abs(a - b)))
                    _require(drift == 0, f"{name} checkpoint drift {drift}")
                    worst = max(worst, drift)
    state = restored.state_dict()
    _require(state["n_samples_seen"] == batches * 16, "lost rows")
    _require(state["batch_count"] == batches, "lost batches")
    _require(state["weight_sum"] == batches * 24, "lost mass")
    return {
        "batches": batches,
        "max_resume_error": worst,
        "rows": batches * 16,
        "weight_sum": batches * 24,
        "unconverged": unconverged,
    }


def real_data(backend: str) -> dict[str, Any]:
    """Reproducible held-out example; normalize using train statistics only."""
    X, y = load_diabetes(return_X_y=True, scaled=False)
    indices = np.random.default_rng(SEED).permutation(len(X))
    train, test = indices[:350], indices[350:]
    X = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
    center, scale = y[train].mean(), y[train].std()
    target = (y - center) / scale
    model = RenewableHuberRegressor(backend=backend)
    for rows in np.array_split(train, 5):
        model.partial_fit(X[rows], target[rows])
    prediction = center + scale * model.predict(X[test])
    r2 = model.score(X[test], target[test])
    mae = float(np.mean(np.abs(prediction - y[test])))
    _require(math.isfinite(r2) and math.isfinite(mae), "invalid held-out metrics")
    return {
        "dataset": "sklearn.load_diabetes",
        "train_rows": len(train),
        "test_rows": len(test),
        "batches": 5,
        "r2": r2,
        "mae": mae,
        "mean_baseline_mae": float(np.mean(np.abs(y[test] - center))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "native_cpu", "native_cuda"), required=True)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--batches", type=int, default=10_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or args.batches < 2:
        parser.error("need at least one trial and two batches")
    report = {
        "schema": "renewable-huber-validation-v1",
        "package": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "backend": args.backend,
        "seed": SEED,
        "oracle": [
            oracle_case(args.backend, penalty, intercept)
            for penalty in ("none", "l1")
            for intercept in (True, False)
        ],
        "contamination": contamination(args.backend, args.trials),
        "held_out": real_data(args.backend),
        "resume": checkpoint_soak(args.backend, args.batches),
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
