"""Sampling uncertainty for local friction diagnostics."""
from math import isfinite, sqrt


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute binomial 95% Wilson score interval."""
    if total <= 0:
        return [0.0, 1.0]
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def rate_summary(hits, total):
    if not 0 <= hits <= total:
        raise ValueError("INVALID_RATE_COUNTS")
    return {"hits": hits, "total": total, "rate": hits / total if total else None,
            "wilson_ci95": wilson_ci(hits, total) if total else None}


def holm(pvalues):
    """Unavailable tests count toward family size and never receive an estimate."""
    if any(p is not None and (not isfinite(p) or not 0 <= p <= 1) for p in pvalues):
        raise ValueError("INVALID_P_VALUE")
    adjusted = [None] * len(pvalues)
    running = 0.
    for i, (index, p) in enumerate(sorted(enumerate(pvalues), key=lambda item: 1 if item[1] is None else item[1])):
        if p is not None:
            running = max(running, min(1., p * (len(pvalues) - i)))
            adjusted[index] = running
    return adjusted
