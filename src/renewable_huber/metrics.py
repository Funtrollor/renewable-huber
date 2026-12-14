"""Regression metrics. Reductions stay in the caller's array namespace."""

from __future__ import annotations

from typing import Any


def r2_score(
    xp: Any, target: Any, prediction: Any, weights: Any | None, weight_sum: float
) -> float:
    """Weighted R², including finite 1/0 scores for constant targets."""
    # Center relative to one observation to preserve constant float32 targets.
    delta = target - target[0]
    residual = (target - prediction) ** 2
    if weights is None:
        mean_delta = xp.mean(delta)
        numerator = xp.sum(residual)
        denominator = xp.sum((delta - mean_delta) ** 2)
    else:
        mean_delta = xp.sum(weights * delta) / weight_sum
        numerator = xp.sum(weights * residual)
        denominator = xp.sum(weights * (delta - mean_delta) ** 2)
    constant = denominator == 0
    one = xp.ones_like(denominator)
    divisor = xp.where(constant, one, denominator)
    perfect = xp.where(numerator == 0, one, xp.zeros_like(one))
    return float(xp.where(constant, perfect, one - numerator / divisor))
