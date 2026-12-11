"""Causal Historical (250d) and RiskMetrics EWMA (lambda=0.94) VaR/CVaR backtesting.

Implements standard bank market-risk backtesting diagnostics:
- Unconditional coverage (Kupiec POF, LR_uc ~ chi2_1)
- Independence of exceptions (Christoffersen, LR_ind ~ chi2_1)
- Conditional coverage (Christoffersen joint, LR_cc = LR_uc + LR_ind ~ chi2_2)
- Basel traffic-light zone on trailing 250 business days at 99% confidence
- Empirical tail severity (mean exception loss / VaR) and predicted ES/VaR ratio
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm


def _safe_log(x: float) -> float:
    return math.log(max(x, 1e-300))


def kupiec_pof(exceptions: np.ndarray, alpha: float) -> dict:
    """Kupiec (1995) Proportion of Failures unconditional coverage test (LR_uc ~ chi2_1)."""
    exc = np.asarray(exceptions, dtype=int)
    n = int(len(exc))
    if n == 0 or not (0.0 < alpha < 1.0):
        raise ValueError("INVALID_KUPIEC_INPUT")
    x = int(exc.sum())
    phat = x / n
    ll_null = (n - x) * _safe_log(1.0 - alpha) + x * _safe_log(alpha)
    ll_alt = 0.0
    if x < n:
        ll_alt += (n - x) * _safe_log(1.0 - phat)
    if x > 0:
        ll_alt += x * _safe_log(phat)
    lr = max(0.0, float(-2.0 * (ll_null - ll_alt)))
    pval = float(chi2.sf(lr, df=1))
    return {
        "n_obs": n,
        "exceptions": x,
        "expected_exceptions": float(n * alpha),
        "observed_rate": float(phat),
        "nominal_alpha": float(alpha),
        "lr_uc": lr,
        "p_value": pval,
        "reject_5pct": bool(pval < 0.05),
    }


def christoffersen_independence(exceptions: np.ndarray) -> dict:
    """Christoffersen (1998) first-order Markov independence test (LR_ind ~ chi2_1)."""
    exc = np.asarray(exceptions, dtype=int)
    if len(exc) < 2:
        raise ValueError("INSUFFICIENT_TRANSITIONS")
    prev_e, curr_e = exc[:-1], exc[1:]
    n00 = int(np.sum((prev_e == 0) & (curr_e == 0)))
    n01 = int(np.sum((prev_e == 0) & (curr_e == 1)))
    n10 = int(np.sum((prev_e == 1) & (curr_e == 0)))
    n11 = int(np.sum((prev_e == 1) & (curr_e == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_tot = n0 + n1
    pi = (n01 + n11) / n_tot if n_tot else 0.0
    pi0 = n01 / n0 if n0 else 0.0
    pi1 = n11 / n1 if n1 else 0.0

    def _bern_ll(k: int, m: int, p: float) -> float:
        out = 0.0
        if k > 0:
            out += k * _safe_log(p)
        if m - k > 0:
            out += (m - k) * _safe_log(1.0 - p)
        return out

    ll_ind = _bern_ll(n01 + n11, n_tot, pi)
    ll_dep = _bern_ll(n01, n0, pi0) + _bern_ll(n11, n1, pi1)
    lr_ind = max(0.0, float(-2.0 * (ll_ind - ll_dep)))
    pval = float(chi2.sf(lr_ind, df=1))
    return {
        "transitions": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
        "pi0": float(pi0),
        "pi1": float(pi1),
        "lr_ind": lr_ind,
        "p_value": pval,
        "reject_5pct": bool(pval < 0.05),
    }


def basel_traffic_light(exceptions_250d: int) -> str:
    """Basel Committee 99% VaR traffic-light zone over a 250-day window."""
    if exceptions_250d < 0:
        raise ValueError("NEGATIVE_EXCEPTIONS")
    if exceptions_250d <= 4:
        return "GREEN"
    if exceptions_250d <= 9:
        return "YELLOW"
    return "RED"


def forecast_historical_var_es(returns: np.ndarray, *, window: int = 250, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling Historical Simulation VaR and ES (expressed as positive loss fractions)."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n <= window or window < 20 or not (0.0 < alpha < 0.5):
        raise ValueError("INVALID_HISTORICAL_VAR_PARAMS")
    var = np.full(n, np.nan, dtype=float)
    es = np.full(n, np.nan, dtype=float)
    for t in range(window, n):
        hist = r[t - window : t]
        losses = -hist
        q = float(np.quantile(losses, 1.0 - alpha))
        tail = losses[losses >= q]
        var[t] = max(0.0, q)
        es[t] = max(var[t], float(tail.mean()) if len(tail) else var[t])
    return var, es


def forecast_ewma_var_es(
    returns: np.ndarray,
    *,
    window: int = 250,
    lam: float = 0.94,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal RiskMetrics Normal EWMA (lambda=0.94) VaR and ES (positive loss fractions)."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n <= window or window < 20 or not (0.0 < lam < 1.0) or not (0.0 < alpha < 0.5):
        raise ValueError("INVALID_EWMA_VAR_PARAMS")
    z = float(norm.ppf(1.0 - alpha))
    es_mult = float(norm.pdf(z) / alpha)
    var = np.full(n, np.nan, dtype=float)
    es = np.full(n, np.nan, dtype=float)

    # Initialize causal variance at t=window using strictly past returns r[:window]
    sigma2 = float(np.var(r[:window], ddof=1))
    for t in range(window, n):
        if t > window:
            sigma2 = lam * sigma2 + (1.0 - lam) * float(r[t - 1] ** 2)
        sigma = math.sqrt(max(sigma2, 1e-16))
        var[t] = z * sigma
        es[t] = es_mult * sigma
    return var, es


def evaluate_var_model(
    returns: np.ndarray,
    var_forecast: np.ndarray,
    es_forecast: np.ndarray,
    *,
    alpha: float,
    dates: list[str] | None = None,
) -> dict:
    """Evaluate one causal VaR/ES forecast series over its valid OOS slice."""
    r = np.asarray(returns, dtype=float)
    var = np.asarray(var_forecast, dtype=float)
    es = np.asarray(es_forecast, dtype=float)
    mask = np.isfinite(r) & np.isfinite(var) & np.isfinite(es)
    r_oos, var_oos, es_oos = r[mask], var[mask], es[mask]
    losses = -r_oos
    exc = (losses > var_oos).astype(int)

    kupiec = kupiec_pof(exc, alpha)
    ind = christoffersen_independence(exc)
    lr_cc = kupiec["lr_uc"] + ind["lr_ind"]
    p_cc = float(chi2.sf(lr_cc, df=2))

    es_over_var_pred = float(np.mean(es_oos / np.maximum(var_oos, 1e-12)))
    if exc.sum() > 0:
        mean_exc_loss = float(losses[exc == 1].mean())
        mean_exc_var = float(var_oos[exc == 1].mean())
        mean_exc_es = float(es_oos[exc == 1].mean())
        realized_es_over_var = float(mean_exc_loss / max(mean_exc_var, 1e-12))
        realized_loss_over_es_pred = float(mean_exc_loss / max(mean_exc_es, 1e-12))
    else:
        mean_exc_loss = mean_exc_var = mean_exc_es = None
        realized_es_over_var = realized_loss_over_es_pred = None

    trailing_250 = None
    rolling_250_basel = None
    oos_dates = [d for d, m in zip(dates, mask, strict=True) if m] if dates is not None else None
    if len(exc) >= 250:
        exc_250 = exc[-250:]
        k250 = kupiec_pof(exc_250, alpha)
        trailing_250 = {
            "window_days": 250,
            "exceptions": int(exc_250.sum()),
            "expected_exceptions": float(250 * alpha),
            "kupiec_p_value": k250["p_value"],
            "basel_zone": basel_traffic_light(int(exc_250.sum())) if abs(alpha - 0.01) < 1e-9 else None,
        }
        if oos_dates is not None:
            trailing_250["start_date"] = oos_dates[-250]
            trailing_250["end_date"] = oos_dates[-1]

        if abs(alpha - 0.01) < 1e-9:
            counts = [int(exc[i : i + 250].sum()) for i in range(len(exc) - 250 + 1)]
            zones = [basel_traffic_light(c) for c in counts]
            max_c = max(counts)
            max_idx = counts.index(max_c)
            zone_counts = {
                "GREEN": int(sum(1 for z in zones if z == "GREEN")),
                "YELLOW": int(sum(1 for z in zones if z == "YELLOW")),
                "RED": int(sum(1 for z in zones if z == "RED")),
            }
            rolling_250_basel = {
                "window_days": 250,
                "windows_evaluated": int(len(counts)),
                "min_exceptions": int(min(counts)),
                "max_exceptions": int(max_c),
                "zone_counts": zone_counts,
                "yellow_or_red_share_pct": float(
                    (zone_counts["YELLOW"] + zone_counts["RED"]) / len(counts) * 100.0
                ),
            }
            if oos_dates is not None:
                rolling_250_basel["peak_window_start"] = oos_dates[max_idx]
                rolling_250_basel["peak_window_end"] = oos_dates[max_idx + 249]

    consecutive_pairs = []
    if oos_dates is not None:
        for i in range(1, len(exc)):
            if exc[i - 1] == 1 and exc[i] == 1:
                consecutive_pairs.append([oos_dates[i - 1], oos_dates[i]])

    out = {
        "oos_days": int(len(r_oos)),
        "alpha": float(alpha),
        "confidence": float(1.0 - alpha),
        "mean_var_pct": float(var_oos.mean() * 100.0),
        "mean_es_pct": float(es_oos.mean() * 100.0),
        "predicted_es_over_var": es_over_var_pred,
        "kupiec_uc": kupiec,
        "christoffersen_ind": ind,
        "christoffersen_cc": {
            "lr_cc": float(lr_cc),
            "p_value": p_cc,
            "reject_5pct": bool(p_cc < 0.05),
        },
        "tail_severity_on_exceptions": {
            "mean_realized_loss_pct": None if mean_exc_loss is None else float(mean_exc_loss * 100.0),
            "mean_var_on_exc_days_pct": None if mean_exc_var is None else float(mean_exc_var * 100.0),
            "mean_es_pred_on_exc_days_pct": None if mean_exc_es is None else float(mean_exc_es * 100.0),
            "realized_loss_over_var": realized_es_over_var,
            "realized_loss_over_es_pred": realized_loss_over_es_pred,
        },
        "trailing_250d": trailing_250,
        "rolling_250d_basel": rolling_250_basel,
    }
    if oos_dates is not None:
        out["oos_start_date"] = oos_dates[0]
        out["oos_end_date"] = oos_dates[-1]
        out["consecutive_exception_pairs"] = consecutive_pairs
    return out


def run_var_cvar_suite(
    returns: np.ndarray,
    *,
    dates: list[str] | None = None,
    window: int = 250,
    lam: float = 0.94,
    alphas: tuple[float, ...] = (0.05, 0.01),
) -> dict:
    """Run pre-declared Historical (250d) and EWMA (lambda=0.94) VaR/CVaR backtest suite."""
    r = np.asarray(returns, dtype=float)
    models = {}
    for alpha in alphas:
        conf_key = f"{int(round((1.0 - alpha) * 100))}pct"
        h_var, h_es = forecast_historical_var_es(r, window=window, alpha=alpha)
        e_var, e_es = forecast_ewma_var_es(r, window=window, lam=lam, alpha=alpha)
        models[f"historical_250d_{conf_key}"] = evaluate_var_model(r, h_var, h_es, alpha=alpha, dates=dates)
        models[f"ewma_094_{conf_key}"] = evaluate_var_model(r, e_var, e_es, alpha=alpha, dates=dates)
    return {
        "window_days": window,
        "ewma_lambda": lam,
        "total_return_days": int(len(r)),
        "oos_days": int(len(r) - window),
        "results": models,
    }
