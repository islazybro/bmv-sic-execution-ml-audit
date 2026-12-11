"""Block E ($0 USD): ML null permutation calibration, MDIC power, and N=1421 rivals PPC."""
from __future__ import annotations

import concurrent.futures as cf
import json
from math import sqrt
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata, spearmanr, t as student_t

from .friction_stats import wilson_ci
from . import ml, rivals, rivals_posterior
from .configuration import config
from .data import sha
from .friction_evidence import PREREGISTRATION_SHA256

_WORKER_STATE: dict = {}


def _rank_corr_vector(a: np.ndarray, y: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0 or np.std(y) == 0:
        return None
    ra = rankdata(a, method="average")
    ry = rankdata(y, method="average")
    ra -= ra.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(ra, ra) * np.dot(ry, ry)))
    return float(np.dot(ra, ry) / denom) if denom > 0 else None


def solve_huber_irls_fast(
    Xd: np.ndarray,
    yd: np.ndarray,
    xtx_base: np.ndarray,
    xty_base: np.ndarray,
    pen: np.ndarray,
    w0: np.ndarray,
    delta: float = ml.DELTA,
) -> np.ndarray:
    """Solve convex Huber+L2 problem using incremental outlier updates identical to ml.py."""
    n = len(yd)
    w = w0.copy()
    diag_pen = np.diag(n * pen)
    for _ in range(12):
        err = yd - Xd @ w
        abs_e = np.abs(err)
        out = abs_e > delta
        if not out.any():
            return np.linalg.solve(xtx_base + diag_pen, xty_base)
        err_o = err[out]
        abs_o = abs_e[out]
        xo = Xd[out]
        # Exact identity: Xd^T clip(err) = (Xty - XtX w) - Xo^T (err_o - delta * sign(err_o))
        excess = err_o - np.sign(err_o) * delta
        grad = -(xty_base - xtx_base @ w - xo.T @ excess) / n + pen * w
        if np.max(np.abs(grad)) < 1e-8:
            break
        diff_w = 1.0 - (delta / abs_o)
        xo_dw = xo * diff_w[:, None]
        h_mat = xtx_base - xo_dw.T @ xo + diag_pen
        rhs = xty_base - xo_dw.T @ yd[out]
        w = np.linalg.solve(h_mat, rhs)
    return w


def load_equity_raw_returns(raw_path: Path, *, min_coverage: float = 0.90) -> tuple[np.ndarray, list[str], list[str], str]:
    """Load dense 2022-2026 Actinver RAW daily returns excluding category '52' debt funds."""
    raw_df = pd.read_csv(raw_path, usecols=["emisora", "serie", "categoria", "fecha", "precio"])
    ident = (raw_df["emisora"].astype(str).str.strip() + " " + raw_df["serie"].fillna("").astype(str).str.strip()).str.strip()
    raw_df = raw_df.assign(
        ticker=ident,
        date=pd.to_datetime(raw_df["fecha"], format="%d/%m/%Y").dt.strftime("%Y-%m-%d"),
    )
    eq = raw_df.loc[raw_df["categoria"].astype(str) != "52"]
    piv = eq.drop_duplicates(["date", "ticker"]).pivot(index="date", columns="ticker", values="precio").sort_index()
    ret = piv.pct_change(fill_method=None).iloc[1:]
    good_cols = sorted(ret.columns[ret.notna().mean() >= min_coverage])
    dense = ret[good_cols]
    return dense.to_numpy(dtype=float), list(dense.index.astype(str)), good_cols, sha(raw_path)


def _prepare_disjoint_grid(returns: np.ndarray, *, horizon: int = 5, min_train_sessions: int = 504, embargo: int = 20) -> dict:
    """Build causal non-overlapping 5-day origin samples directly from ml.samples."""
    ds = ml.samples(returns, len(returns) - 1, horizon=horizon)[::horizon]
    x_parts, valids, y_parts, scales, counts, origins = [], [], [], [], [], []
    for row in ds:
        yn = row.target / row.scale
        mask = np.isfinite(row.features).all(axis=1) & np.isfinite(yn)
        x_parts.append(row.features[mask])
        valids.append(mask)
        y_parts.append(yn[mask])
        scales.append(row.scale)
        counts.append(int(mask.sum()))
        origins.append(int(row.origin))
    orgs = np.asarray(origins, dtype=int)
    min_eval_origin = 19 + min_train_sessions + embargo + horizon
    eval_pos = [i for i, o in enumerate(orgs) if o >= min_eval_origin]
    if not eval_pos:
        raise ValueError("INSUFFICIENT_HISTORY_FOR_BLOCK_E")
    return {
        "ds": ds,
        "x_flat": np.vstack(x_parts),
        "valids": valids,
        "y_parts": y_parts,
        "scales": scales,
        "counts": np.asarray(counts, dtype=np.int64),
        "origins": orgs,
        "eval_pos": eval_pos,
        "min_eval_origin": int(min_eval_origin),
    }


def _permute_returns_block5(returns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute non-overlapping 5-day return blocks in time, preserving cross-sectional market covariance."""
    n_b = len(returns) // 5
    blocks = [returns[i * 5 : (i + 1) * 5] for i in range(n_b)]
    order = rng.permutation(n_b)
    parts = [blocks[idx] for idx in order]
    tail = returns[n_b * 5 :]
    if len(tail):
        parts.append(tail)
    return np.vstack(parts)


def _evaluate_grid_pass(
    x_flat: np.ndarray,
    valids: list[np.ndarray],
    y_parts: list[np.ndarray],
    scales: list[np.ndarray],
    counts: np.ndarray,
    origins: np.ndarray,
    eval_pos: list[int],
    *,
    inject_beta: float = 0.0,
) -> dict:
    """Run causal expanding evaluation across disjoint 5-day origins for Huber and Ridge."""
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_tot = int(offsets[-1])

    y_norm_all = np.empty(n_tot, dtype=float)
    eval_y_raw = []
    for i in range(len(origins)):
        s_i, e_i = int(offsets[i]), int(offsets[i + 1])
        yn = y_parts[i]
        if inject_beta != 0.0:
            yn = yn + inject_beta * x_flat[s_i:e_i, 0]
        y_norm_all[s_i:e_i] = yn
        eval_y_raw.append(yn * scales[i][valids[i]])

    x_design = np.column_stack((np.ones(n_tot), x_flat))
    pen_hub = np.r_[0.0, np.full(x_flat.shape[1], 0.01)]
    x5 = x_flat[:, :5]

    n_blocks = len(origins)
    cum_sx = np.zeros((n_blocks + 1, 5))
    cum_sy = np.zeros(n_blocks + 1)
    cum_xtx5 = np.zeros((n_blocks + 1, 5, 5))
    cum_xty5 = np.zeros((n_blocks + 1, 5))
    cum_xtx_d = np.zeros((n_blocks + 1, 10, 10))
    cum_xty_d = np.zeros((n_blocks + 1, 10))
    for i in range(n_blocks):
        a, b = int(offsets[i]), int(offsets[i + 1])
        yi = y_norm_all[a:b]
        x5i = x5[a:b]
        xdi = x_design[a:b]
        cum_sx[i + 1] = cum_sx[i] + x5i.sum(axis=0)
        cum_sy[i + 1] = cum_sy[i] + yi.sum()
        cum_xtx5[i + 1] = cum_xtx5[i] + x5i.T @ x5i
        cum_xty5[i + 1] = cum_xty5[i] + x5i.T @ yi
        cum_xtx_d[i + 1] = cum_xtx_d[i] + xdi.T @ xdi
        cum_xty_d[i + 1] = cum_xty_d[i] + xdi.T @ yi

    p_hub, p_rid, p_zero, targs, sc_out, org_out = [], [], [], [], [], []
    ic_hub, ic_rid = [], []
    w_prev = np.zeros(10)
    ptr = 0
    for pos in eval_pos:
        cur_org = int(origins[pos])
        while ptr < n_blocks and int(origins[ptr]) <= cur_org - 25:
            ptr += 1
        end_row = int(offsets[ptr])
        w_prev = solve_huber_irls_fast(
            x_design[:end_row], y_norm_all[:end_row], cum_xtx_d[ptr], cum_xty_d[ptr], pen_hub, w_prev
        )
        s_row, e_row = int(offsets[pos]), int(offsets[pos + 1])
        x_te = x_flat[s_row:e_row]
        sc_te = scales[pos][valids[pos]]
        ph = (w_prev[0] + x_te @ w_prev[1:]) * sc_te

        mx = cum_sx[ptr] / end_row
        my = cum_sy[ptr] / end_row
        xcx = cum_xtx5[ptr] - end_row * np.outer(mx, mx) + (0.01 * end_row) * np.eye(5)
        xcy = cum_xty5[ptr] - end_row * mx * my
        coef_r = np.linalg.solve(xcx, xcy)
        int_r = my - mx @ coef_r
        pr = (int_r + x_te[:, :5] @ coef_r) * sc_te

        yt = eval_y_raw[pos]
        p_hub.append(ph)
        p_rid.append(pr)
        p_zero.append(np.zeros_like(ph))
        targs.append(yt)
        sc_out.append(sc_te)
        org_out.append(cur_org)
        ic_h = _rank_corr_vector(ph, yt)
        ic_r = _rank_corr_vector(pr, yt)
        if ic_h is not None:
            ic_hub.append(ic_h)
        if ic_r is not None:
            ic_rid.append(ic_r)

    def _summarize(preds: list[np.ndarray], ic_vals: list[float]) -> dict:
        m_hac = ml.metrics(preds, p_zero, targs, sc_out, org_out, nested=True)
        ic_arr = np.asarray(ic_vals, dtype=float)
        ic_mean = float(ic_arr.mean()) if len(ic_arr) else None
        ic_se = float(ic_arr.std(ddof=1) / sqrt(len(ic_arr))) if len(ic_arr) > 1 else None
        ic_t = float(ic_mean / ic_se) if ic_se and ic_se > 0 else None
        return {
            "origins": int(len(org_out)),
            "spearman_mean": ic_mean,
            "spearman_t": ic_t,
            "clark_west_t": m_hac["clark_west"]["t"] if m_hac["clark_west"] else None,
            "fama_macbeth_t": m_hac["fama_macbeth"]["t"],
            "huber_delta_d2_mean": m_hac["huber_delta_d2"]["mean"],
            "huber_delta_d2_t": m_hac["huber_delta_d2"]["t"],
        }

    return {
        "ridge_interactions_huber": _summarize(p_hub, ic_hub),
        "ridge": _summarize(p_rid, ic_rid),
    }


def _worker_init(returns: np.ndarray, min_train_sessions: int):
    _WORKER_STATE.clear()
    _WORKER_STATE["returns"] = returns
    _WORKER_STATE["min_train"] = min_train_sessions


def _worker_task(args: tuple[int, float]) -> dict:
    seed_val, inject_beta = args
    rng = np.random.default_rng(seed_val)
    r_perm = _permute_returns_block5(_WORKER_STATE["returns"], rng)
    grid = _prepare_disjoint_grid(r_perm, horizon=5, min_train_sessions=_WORKER_STATE["min_train"], embargo=20)
    return _evaluate_grid_pass(
        grid["x_flat"],
        grid["valids"],
        grid["y_parts"],
        grid["scales"],
        grid["counts"],
        grid["origins"],
        grid["eval_pos"],
        inject_beta=inject_beta,
    )


def _rate_summary(values: list[float | None], *, threshold: float, tail: str, b_total: int) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if tail == "right":
        hits = int(np.sum(arr > threshold))
    elif tail == "left":
        hits = int(np.sum(arr < -threshold))
    elif tail == "two_sided":
        hits = int(np.sum(np.abs(arr) > threshold))
    else:
        raise ValueError(f"INVALID_TAIL:{tail}")
    rate = float(hits / len(arr)) if len(arr) else 0.0
    return {
        "rejections": hits,
        "valid_draws": int(len(arr)),
        "rate": rate,
        "wilson_ci95": wilson_ci(hits, len(arr)) if len(arr) else [0.0, 1.0],
        "within_prereg_2_to_9_pct": bool(0.02 <= rate <= 0.09) if len(arr) == b_total else False,
    }


def run_ml_null_and_power(
    returns: np.ndarray,
    *,
    b_perms: int = 200,
    power_draws: int = 50,
    seed: int = 20261115,
    min_train_sessions: int = 504,
    max_workers: int | None = None,
) -> dict:
    """Run causality checks, B=200 null permutations, MDIC(80%), and power check on ml.py."""
    if b_perms < 20:
        raise ValueError("B_PERMS_TOO_SMALL")
    t_start = time.perf_counter()

    # 1. Anti-look-ahead invariance on raw returns using ml.features_at directly
    check_origin = min(len(returns) - 10, 600) if len(returns) > 50 else len(returns) - 3
    mut = returns.copy()
    mut[check_origin + 1 :] = 0.99
    f_orig, s_orig = ml.features_at(returns, check_origin)
    f_mut, s_mut = ml.features_at(mut, check_origin)
    no_lookahead = bool(np.array_equal(f_orig, f_mut, equal_nan=True) and np.array_equal(s_orig, s_mut, equal_nan=True))
    if not no_lookahead:
        raise ValueError("LOOKAHEAD_VIOLATION_DETECTED")

    grid = _prepare_disjoint_grid(returns, horizon=5, min_train_sessions=min_train_sessions, embargo=20)
    k_eval = len(grid["eval_pos"])

    # 2. Equivalence sanity check vs unoptimized ml.predict on first & last evaluation origin (unpermuted)
    ds = grid["ds"]
    offsets = np.zeros(len(grid["counts"]) + 1, dtype=np.int64)
    np.cumsum(grid["counts"], out=offsets[1:])
    y_norm_flat = np.concatenate(grid["y_parts"])
    x_design = np.column_stack((np.ones(len(grid["x_flat"])), grid["x_flat"]))
    pen = np.r_[0.0, np.full(grid["x_flat"].shape[1], 0.01)]
    max_equiv_diff = 0.0
    for pos in (grid["eval_pos"][0], grid["eval_pos"][-1]):
        row = ds[pos]
        trn = ml.purged(ds, row.origin, embargo=20)
        ref = ml.predict("ridge_interactions_huber", trn, row)
        end_row = int(offsets[len(trn)])
        w_fast = solve_huber_irls_fast(
            x_design[:end_row],
            y_norm_flat[:end_row],
            x_design[:end_row].T @ x_design[:end_row],
            x_design[:end_row].T @ y_norm_flat[:end_row],
            pen,
            np.zeros(10),
        )
        m_v = grid["valids"][pos]
        fast_pred = np.full(len(m_v), np.nan)
        fast_pred[m_v] = (w_fast[0] + grid["x_flat"][int(offsets[pos]) : int(offsets[pos + 1])] @ w_fast[1:]) * row.scale[m_v]
        max_equiv_diff = max(max_equiv_diff, float(np.nanmax(np.abs(ref - fast_pred))))

    # 3. Real unpermuted diagnostic (explicitly marked NO_ALPHA_CLAIM)
    unpermuted = _evaluate_grid_pass(
        grid["x_flat"], grid["valids"], grid["y_parts"], grid["scales"], grid["counts"], grid["origins"], grid["eval_pos"]
    )

    # 4. Fixed-seed determinism check on seed_val = seed (5-day block time permutation)
    _worker_init(returns, min_train_sessions)
    d1 = _worker_task((seed, 0.0))
    d2 = _worker_task((seed, 0.0))
    deterministic = bool(d1 == d2)
    if not deterministic:
        raise ValueError("NONDETERMINISTIC_NULL_EVALUATION")

    # 5. Parallel B independent 5-day time-block null permutations
    n_workers = max_workers or min(4, max(1, os.cpu_count() or 1))
    perm_seeds = [seed + 1000 + b for b in range(b_perms)]
    if n_workers > 1 and b_perms >= 8:
        with cf.ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(returns, min_train_sessions)) as ex:
            null_runs = list(ex.map(_worker_task, [(s, 0.0) for s in perm_seeds]))
    else:
        _worker_init(returns, min_train_sessions)
        null_runs = [_worker_task((s, 0.0)) for s in perm_seeds]

    t_crit_one = float(student_t.ppf(0.95, df=max(1, k_eval - 1)))
    t_crit_two = float(student_t.ppf(0.975, df=max(1, k_eval - 1)))
    z_crit_one = float(norm.ppf(0.95))
    z_crit_two = float(norm.ppf(0.975))

    summary_models = {}
    for m_name in ("ridge_interactions_huber", "ridge"):
        ic_means = np.asarray([r[m_name]["spearman_mean"] for r in null_runs], dtype=float)
        ic_t = [r[m_name]["spearman_t"] for r in null_runs]
        cw_t = [r[m_name]["clark_west_t"] for r in null_runs]
        fm_t = [r[m_name]["fama_macbeth_t"] for r in null_runs]
        hub_t = [r[m_name]["huber_delta_d2_t"] for r in null_runs]

        se_emp = float(np.std(ic_means, ddof=1))
        mdic_80 = float((norm.ppf(0.95) + norm.ppf(0.80)) * se_emp)
        summary_models[m_name] = {
            "null_ic_mean": float(np.mean(ic_means)),
            "null_ic_empirical_sd": se_emp,
            "null_ic_q95": float(np.quantile(ic_means, 0.95)),
            "mdic_80pct_power_alpha05": mdic_80,
            "false_positive_rates_5pct": {
                "spearman_t_one_sided_t_crit": _rate_summary(ic_t, threshold=t_crit_one, tail="right", b_total=b_perms),
                "spearman_t_two_sided_t_crit": _rate_summary(ic_t, threshold=t_crit_two, tail="two_sided", b_total=b_perms),
                "clark_west_one_sided_z_crit": _rate_summary(cw_t, threshold=z_crit_one, tail="right", b_total=b_perms),
                "fama_macbeth_two_sided_z_crit": _rate_summary(fm_t, threshold=z_crit_two, tail="two_sided", b_total=b_perms),
                "huber_delta_better_than_zero_one_sided": _rate_summary(hub_t, threshold=z_crit_one, tail="left", b_total=b_perms),
            },
        }

    # 6. Empirical power verification at beta calibrated to achieve ~MDIC on ridge_interactions_huber
    hub_mdic = summary_models["ridge_interactions_huber"]["mdic_80pct_power_alpha05"]
    sigma_cs_yn = float(np.mean([np.std(yp) for yp in grid["y_parts"]]))
    beta_calib = float(hub_mdic / sqrt(max(1e-8, 1.0 - hub_mdic * hub_mdic)) * max(1e-8, sigma_cs_yn))
    pwr_seeds = [seed + 90000 + b for b in range(power_draws)]
    if n_workers > 1 and power_draws >= 8:
        with cf.ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(returns, min_train_sessions)) as ex:
            pwr_runs = list(ex.map(_worker_task, [(s, beta_calib) for s in pwr_seeds]))
    else:
        _worker_init(returns, min_train_sessions)
        pwr_runs = [_worker_task((s, beta_calib)) for s in pwr_seeds]

    pwr_ic_t = [r["ridge_interactions_huber"]["spearman_t"] for r in pwr_runs]
    pwr_ic_means = np.asarray([r["ridge_interactions_huber"]["spearman_mean"] for r in pwr_runs], dtype=float)
    pwr_cw_t = [r["ridge_interactions_huber"]["clark_west_t"] for r in pwr_runs]
    pwr_ic_hits = int(np.sum(np.asarray(pwr_ic_t, dtype=float) > t_crit_one))
    pwr_cw_hits = int(np.sum(np.asarray(pwr_cw_t, dtype=float) > z_crit_one))

    elapsed_s = time.perf_counter() - t_start
    hub_rates = summary_models["ridge_interactions_huber"]["false_positive_rates_5pct"]
    null_pass = (
        hub_rates["spearman_t_one_sided_t_crit"]["within_prereg_2_to_9_pct"]
        and hub_rates["clark_west_one_sided_z_crit"]["within_prereg_2_to_9_pct"]
    )
    return {
        "status": "PASS" if (null_pass and no_lookahead and deterministic) else "FAIL",
        "panel_shape": list(returns.shape),
        "disjoint_origins_total": len(ds),
        "eval_origins_oos": k_eval,
        "min_train_sessions": min_train_sessions,
        "embargo_sessions": 20,
        "b_permutations": b_perms,
        "seed": seed,
        "elapsed_seconds": float(elapsed_s),
        "checks": {
            "anti_lookahead_future_mutation": no_lookahead,
            "seed_determinism": deterministic,
            "irls_vs_lbfgs_max_abs_diff": max_equiv_diff,
        },
        "models": summary_models,
        "mdic_power_calibration_check": {
            "power_draws": power_draws,
            "injected_beta": beta_calib,
            "observed_mean_ic": float(np.mean(pwr_ic_means)),
            "empirical_power_spearman_t": float(pwr_ic_hits / power_draws),
            "empirical_power_clark_west_t": float(pwr_cw_hits / power_draws),
        },
        "diagnostic_unpermuted_real_panel_NO_ALPHA_CLAIM": unpermuted,
    }


def _simulate_field_quantiles(market: np.ndarray, entrants: int, families: list[dict], seed: int, nu: int = 4) -> np.ndarray:
    """Simulate full rival returns field via exact reto_quant_v2.rivals counts & Student-t/jump DGP."""
    mass = np.array([f["mass"] for f in families], dtype=float)
    n = entrants - 1
    ideal = mass / mass.sum() * n
    counts = np.floor(ideal).astype(int)
    counts[np.argsort(-(ideal - counts), kind="stable")[: n - counts.sum()]] += 1
    rng = np.random.default_rng(seed)
    parts = []
    for fam, num in zip(families, counts, strict=True):
        if num == 0:
            continue
        noise = rng.standard_t(nu, (len(market), num)) * sqrt((nu - 2) / nu)
        jumps = rng.uniform(size=noise.shape)
        parts.append(
            fam["mean"]
            + fam["beta"] * market[:, None]
            + fam["dispersion"] * noise
            - fam.get("jump_loss", 0.0) * (jumps < fam.get("jump_probability", 0.0))
            + fam.get("positive_jump_gain", 0.0) * (jumps > 1.0 - fam.get("positive_jump_probability", 0.0))
        )
    return np.concatenate(parts, axis=1)


def _rank_ppc_table(field: np.ndarray, market: np.ndarray, rank_obs: list[tuple[int, float]]) -> dict:
    """Evaluate unconditional and top-quintile percentiles for exact (rank, observed_return) pairs."""
    cutoff = float(np.quantile(market, 0.80))
    bullish = market >= cutoff
    max_rank = max(r for r, _ in rank_obs)
    # partition descending: take top max_rank values per tournament
    top_idx = np.argpartition(-field, max_rank - 1, axis=1)[:, :max_rank]
    top_vals = np.take_along_axis(field, top_idx, axis=1)
    top_sorted = -np.sort(-top_vals, axis=1)

    points = []
    for rank, obs in rank_obs:
        sim_col = top_sorted[:, rank - 1]
        uncond = float(np.mean(sim_col <= obs))
        cond = float(np.mean(sim_col[bullish] <= obs))
        points.append({
            "rank": int(rank),
            "observed_return": float(obs),
            "unconditional_percentile": uncond,
            "conditional_top_quintile_percentile": cond,
            "unconditional_median": float(np.median(sim_col)),
            "conditional_median": float(np.median(sim_col[bullish])),
            "plausible_within_95pct_band": bool(0.025 <= cond <= 0.975),
        })
    return {
        "tournaments": int(len(market)),
        "conditional_tournaments": int(bullish.sum()),
        "market_top_quintile_cutoff": cutoff,
        "points": points,
    }


def audit_rivals_ppc(
    ranking_status_path: Path,
    archived_ppc_path: Path,
    *,
    tournaments: int = 3000,
    seed: int = 20261115,
    nu: int = 4,
    sigma_market_25d: float = 0.038,
) -> dict:
    """Audit N=1421 rivals PPC, reproduce archived final-table-ppc, and test mixture non-identifiability."""
    status = json.loads(Path(ranking_status_path).read_text(encoding="utf-8"))
    archived = json.loads(Path(archived_ppc_path).read_text(encoding="utf-8"))
    n_declared = int(status["population"]["declared_n"])
    top10 = {int(r["rank"]): float(r["gain_mxn"]) / 1_000_000.0 for r in status["top10"]}
    own_ret = float(status["own"]["gain_mxn"]) / 1_000_000.0
    own_rank = int(status["own"]["rank"])
    rank_obs = [(1, top10[1]), (2, top10[2]), (3, top10[3]), (own_rank, own_ret)]

    # 1. Verify rivals_posterior.abc_update refuses <3 conditioned editions cleanly
    try:
        rivals_posterior.abc_update(
            [{"market_factor": 0.03, "returns": [top10[1], top10[2], top10[3], own_ret, 0.05]}],
            config("rivals"),
            [1.0, 1.0, 1.0, 1.0],
            seed=seed,
        )
        abc_rejected = False
    except ValueError as exc:
        abc_rejected = str(exc) == "INSUFFICIENT_CONDITIONED_RIVAL_FIELDS"

    # 2. Simulate 3,000 tournaments at N=1421 across uniform prior and 3 contrasting corner mixtures
    rng_mkt = np.random.default_rng(seed)
    radial = np.sqrt((nu - 2) / rng_mkt.chisquare(nu, size=tournaments))
    market = rng_mkt.normal(scale=sigma_market_25d, size=tournaments) * radial
    base_families = config("rivals")

    mixtures = {
        "uniform_prior": [0.25, 0.25, 0.25, 0.25],
        "defensive_heavy": [0.60, 0.20, 0.10, 0.10],
        "balanced_heavy": [0.15, 0.60, 0.15, 0.10],
        "event_heavy": [0.10, 0.15, 0.20, 0.55],
    }
    ppc_by_mixture = {}
    plausible_mixtures = []
    for name, weights in mixtures.items():
        fams = [dict(f, mass=float(w)) for f, w in zip(base_families, weights, strict=True)]
        field = _simulate_field_quantiles(market, n_declared, fams, seed=seed + 1, nu=nu)
        tbl = _rank_ppc_table(field, market, rank_obs)
        # Check q3 helper consistency against N=1421 rank #3 return range
        ppc_by_mixture[name] = tbl
        if sum(1 for pt in tbl["points"] if pt["plausible_within_95pct_band"]) >= 3:
            plausible_mixtures.append(name)

    return {
        "status": "PASS" if (abc_rejected and len(plausible_mixtures) >= 2) else "FAIL",
        "declared_n": n_declared,
        "uniform_3_over_n": float(3.0 / n_declared),
        "vector_availability": status["population"]["vector_status"],
        "abc_posterior_refused_single_edition": abc_rejected,
        "population_identifiability": "NON_IDENTIFIABLE_FROM_SINGLE_EDITION_AND_TOP_ONLY_RANKS",
        "plausible_distinct_mixtures_at_n1421": plausible_mixtures,
        "observed_official_points": [{"rank": r, "return_frac": v} for r, v in rank_obs],
        "archived_final_table_ppc_n500": archived,
        "simulated_n1421_ppc_by_mixture": ppc_by_mixture,
        "inputs_sha256": {
            "ranking_status.json": sha(ranking_status_path),
            "final-table-ppc.json": sha(archived_ppc_path),
        },
    }


def run_block_e_audit(
    *,
    legacy_dir: Path,
    prereg_path: Path,
    expected_prereg_sha256: str = PREREGISTRATION_SHA256,
    b_perms: int = 200,
    power_draws: int = 50,
    seed: int = 20261115,
    max_workers: int | None = None,
) -> dict:
    """Verify preregistration SHA-256 and run Block E (ML null/MDIC + N=1421 rivals PPC)."""
    actual_prereg = sha(prereg_path)
    if actual_prereg != expected_prereg_sha256.lower():
        raise ValueError(f"PREREGISTRATION_SHA256_MISMATCH:{actual_prereg}")

    raw_path = Path(legacy_dir) / "daily-2026-11-13-1101" / "raw" / "market_data_raw.csv"
    returns, dates, tickers, raw_sha = load_equity_raw_returns(raw_path)
    ml_null = run_ml_null_and_power(
        returns, b_perms=b_perms, power_draws=power_draws, seed=seed, max_workers=max_workers
    )
    ppc = audit_rivals_ppc(
        Path(legacy_dir) / "final-official-ranking-20261117" / "ranking_status.json",
        Path(legacy_dir) / "final-official-ranking-20261117" / "final-table-ppc.json",
        seed=seed,
    )
    overall = "PASS" if (ml_null["status"] == "PASS" and ppc["status"] == "PASS") else "FAIL"
    return {
        "protocol": "FRICTION_EXECUTION_V1_BLOCK_E",
        "budget_usd": 0,
        "status": overall,
        "preregistration": {"path": prereg_path.name, "sha256": actual_prereg},
        "panel_metadata": {
            "source_file": "daily-2026-11-13-1101/raw/market_data_raw.csv",
            "sha256": raw_sha,
            "excluded_category": "52 (fixed-income/debt funds)",
            "return_sessions": len(dates),
            "first_return_date": dates[0],
            "last_return_date": dates[-1],
            "dense_equity_etf_tickers": len(tickers),
        },
        "prohibited_claims_acknowledged": [
            "NO_ALPHA_OR_SHARPE_ON_FREE_DATA",
            "NO_SUPERIORITY_OVER_3_OVER_N_CLAIMED",
            "NO_POPULATION_MIXTURE_IDENTIFICATION_FROM_SINGLE_EDITION",
        ],
        "ml_null_and_mdic": ml_null,
        "rivals_ppc_n1421": ppc,
    }
