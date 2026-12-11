"""Pre-registered empirical friction, OHLC spread proxy, and fill execution audit."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .friction_stats import rate_summary, holm
from .configuration import config
from .data import instant, sha
from .spreads import _v1_descriptive_estimator, _abdi_ranaldo_moments, corwin_schultz, spread_estimator

PREREGISTRATION_SHA256 = "b5cbbfd261bbe930966e5e149d318a3ad18d75dfdb59f957148c617e85e09915"
V1_1_SHA256 = "121a53cdc1a28d412414f6df3456a116920a38e457ddc9f6b876ca038ae77e03"
CONSUMED_HOLDOUT = "2026-11-13"
DEFAULT_SPLIT_CUTOFF = "2026-11-12"
MIN_TEMPORAL_TEST_DAYS = 5
MIN_INTERVAL_OBS = 30
MIN_OHLC_MATCHED = 15
MIN_SPEARMAN = 0.50
COVERAGE_BAND = (0.70, 0.90)

LOCAL_CODES = {
    "AC": "AC",
    "ACTDUALB": "ACTDUAL B",
    "ACTINVRB": "ACTINVR B",
    "CHDRAUIB": "CHDRAUIB",
    "FEMSAUBD": "FEMSA UBD",
    "FIBRAMQ12": "FIBRAMQ 12",
    "FUNO11": "FUNO 11",
    "GCC": "GCC",
    "GENTERA": "GENTERA",
    "KOFUBL": "KOF UBL",
    "NAFTRACISHRS": "NAFTRAC ISHRS",
    "PINFRA": "PINFRA",
    "SIGMAFA": "SIGMAF A",
    "WALMEX": "WALMEX",
}

SIC_CODES = {
    "AAPL": "AAPL",
    "ABBV": "ABBV",
    "BRKB": "BRKB",
    "BRK-B": "BRKB",
    "FSLR": "FSLR",
    "JPM": "JPM",
    "KO": "KO",
    "MA": "MA",
    "MSFT": "MSFT",
    "ROKU": "ROKU",
    "SOFI": "SOFI",
    "TMO": "TMO",
    "TX": "TX",
    "UPST": "UPST",
    "V": "V",
    "XOM": "XOM",
}

EXCLUDED_LOCAL_EQUITY_PROXIES = frozenset({"ACTDUAL B", "ACTINVR B"})

DEFAULT_QUOTE_FILES = (
    ("2026-11-07", "audit", "2026-11-07T18:00:00Z", "portal-audit-2026-11-07/quote_ui_inspection.json"),
    ("2026-11-09", "midday", "2026-11-09T17:30:00Z", "daily-2026-11-09-1114/spread_snapshot_20261109.json"),
    ("2026-11-09", "close", "2026-11-09T22:15:00Z", "daily-2026-11-09-1601/spread_snapshot_20261109_close.json"),
    ("2026-11-10", "midday", "2026-11-10T17:30:00Z", "daily-2026-11-10-1119/spread_snapshot_20261110.json"),
    ("2026-11-10", "close", "2026-11-10T22:50:00Z", "daily-2026-11-10-1650/spread_snapshot_20261110_close.json"),
    ("2026-11-11", "midday", "2026-11-11T17:40:00Z", "daily-2026-11-11-1126/spread_snapshot_20261111.json"),
    ("2026-11-11", "close", "2026-11-11T21:15:00Z", "daily-2026-11-11-1600/spread_snapshot_20261111_close.json"),
    ("2026-11-12", "midday", "2026-11-12T18:00:00Z", "daily-2026-11-12-0930/inputs/sibolsa_snapshot.json"),
    ("2026-11-12", "close", "2026-11-12T22:10:00Z", "daily-2026-11-12-1600/inputs/sibolsa_snapshot.json"),
    ("2026-11-13", "midday", "2026-11-13T17:15:00Z", "daily-2026-11-13-1101/spread_snapshot_20261113_midday.json"),
    ("2026-11-13", "close", "2026-11-13T21:15:00Z", "daily-2026-11-13-1506/costos_close.json"),
)

_MONTHS_ES = {
    "ENE": "01", "FEB": "02", "MAR": "03", "ABR": "04", "MAY": "05", "JUN": "06",
    "JUL": "07", "AGO": "08", "SEP": "09", "OCT": "10", "NOV": "11", "DIC": "12",
}


def canonical_ticker(raw: str) -> tuple[str, str]:
    """Map raw ticker label onto canonical code and closed BMV/SIC bucket."""
    compact = re.sub(r"[^A-Z0-9-]", "", str(raw or "").upper())
    if compact in LOCAL_CODES:
        return LOCAL_CODES[compact], "Local"
    if compact in SIC_CODES:
        return SIC_CODES[compact], "SIC"
    raise ValueError(f"UNKNOWN_TICKER_BUCKET:{raw}")


def _parse_number(value) -> float | None:
    if value is None:
        return None
    cleaned = str(value).replace("$", "").replace(",", "").replace("MXN", "").strip()
    if cleaned in {"", "-", "None", "N/A", "nan"}:
        return None
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return num if np.isfinite(num) and num > 0 else None


def _parse_qty(value) -> float | None:
    if value is None:
        return None
    cleaned = str(value).replace(",", "").strip()
    if cleaned in {"", "-", "None", "N/A", "nan"}:
        return None
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return num if np.isfinite(num) else None


def _missing_reason(session_window: str, bid: float | None, ask: float | None, bq: float | None, aq: float | None) -> str:
    if session_window == "audit":
        return "WEEKEND_OR_CLOSED"
    if bid is None and ask is None:
        return "NO_BOTH_SIDES"
    if bid is None:
        return "NO_BID"
    if ask is None:
        return "NO_ASK"
    if ask < bid:
        return "CROSSED_BOOK"
    if (bq is not None and bq <= 0) or (aq is not None and aq <= 0):
        return "ZERO_SIZE"
    return "INVALID"


def load_quote_captures(root: Path, specs=DEFAULT_QUOTE_FILES, *, strict=False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse all raw bid/ask snapshot JSON files into a normalized quote table."""
    rows = []
    source_sha = {}
    for date_str, window, fallback_utc, rel in specs:
        path = Path(root) / rel
        source_sha[rel] = sha(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = []
        if isinstance(payload, dict):
            for key in ("quotes", "rows", "in_scope", "extra", "records"):
                part = payload.get(key)
                if isinstance(part, list):
                    items.extend(part)
        for idx, item in enumerate(items):
            raw_sym = item.get("symbol") or item.get("ticker") or ""
            ticker, bucket = canonical_ticker(raw_sym)
            bid = _parse_number(item.get("bid") if "bid" in item else item.get("bid_price_mxn"))
            ask = _parse_number(item.get("ask") if "ask" in item else item.get("ask_price_mxn"))
            last = _parse_number(item.get("last") if "last" in item else item.get("price") or item.get("price_mxn"))
            bq = _parse_qty(item.get("bid_quantity") if "bid_quantity" in item else (item.get("bid_qty", item.get("bid_size_display")) if strict else item.get("bid_qty") or item.get("bid_size_display")))
            aq = _parse_qty(item.get("ask_quantity") if "ask_quantity" in item else (item.get("ask_qty", item.get("ask_size_display")) if strict else item.get("ask_qty") or item.get("ask_size_display")))
            ts_raw = item.get("captured_utc") or item.get("quote_utc") or item.get("read_utc") or fallback_utc
            ts = instant(ts_raw).isoformat().replace("+00:00", "Z")
            if strict and instant(ts).tz_convert("America/Mexico_City").date().isoformat() != date_str:
                raise ValueError("CAPTURE_DATE_TIMESTAMP_MISMATCH")
            valid_qty = (bq is None or bq > 0) and (aq is None or aq > 0)
            if strict:
                valid_qty = bq is not None and bq > 0 and aq is not None and aq > 0
            valid = (window != "audit") and (bid is not None) and (ask is not None) and (ask >= bid) and valid_qty
            mid = (bid + ask) / 2.0 if valid else None
            spread_bps = ((ask - bid) / mid * 10_000.0) if valid else None
            reason = "VALID_TWO_SIDED" if valid else _missing_reason(window, bid, ask, bq, aq)
            if strict and reason == "INVALID" and (bq is None or aq is None):
                reason = "MISSING_SIZE"
            rows.append({
                "date": date_str,
                "session_window": window,
                "ticker": ticker,
                "raw_symbol": str(raw_sym).strip(),
                "market_bucket": bucket,
                "currency": "MXN",
                "last": last,
                "bid": bid,
                "ask": ask,
                "bid_qty": bq,
                "ask_qty": aq,
                "mid": mid,
                "spread_bps": spread_bps,
                "valid_two_sided": valid,
                "fill_state": "ADMITTED" if valid else "MISSING_SIDE_NO_FILL",
                "reason": reason,
                "available_at": ts,
                "source_file": rel,
                "row_order": idx,
            })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["date", "available_at", "ticker", "row_order"]).reset_index(drop=True)
    return frame, source_sha


def deduplicate_quotes(frame: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """Collapse quote snapshots deterministically at session or day granularity."""
    valid = frame.loc[frame["valid_two_sided"]].copy()
    if valid.empty:
        return valid
    if granularity == "session":
        ordered = valid.sort_values(["date", "session_window", "ticker", "market_bucket", "available_at", "row_order"])
        return ordered.drop_duplicates(["date", "session_window", "ticker", "market_bucket"], keep="first").reset_index(drop=True)
    if granularity == "day":
        priority = {"close": 0, "midday": 1, "audit": 2}
        valid = valid.assign(_prio=valid["session_window"].map(priority).fillna(9))
        ordered = valid.sort_values(["date", "ticker", "market_bucket", "_prio", "available_at", "row_order"])
        return ordered.drop_duplicates(["date", "ticker", "market_bucket"], keep="first").drop(columns=["_prio"]).reset_index(drop=True)
    raise ValueError(f"UNSUPPORTED_GRANULARITY:{granularity}")


def _v1_cluster_bootstrap_ci(df: pd.DataFrame, cluster_col: str, fn, *, seed: int = 20261115, draws: int = 2000) -> list[float] | None:
    clusters = sorted(df[cluster_col].unique())
    if len(clusters) < 2:
        return None
    grouped = {c: df.loc[df[cluster_col].eq(c)] for c in clusters}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        picks = rng.choice(clusters, size=len(clusters), replace=True)
        sample = pd.concat([grouped[c] for c in picks], ignore_index=True)
        out = fn(sample)
        if out is not None and np.isfinite(out):
            vals.append(float(out))
    if len(vals) < 100:
        return None
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def _cluster_bootstrap_ci(df, *, seed=20261115, draws=2000):
    """Paired MAE improvement; every sampled day carries all its observations."""
    daily = df.groupby("date", sort=True)["diff_abs"].agg(["sum", "count"])
    if len(daily) < 2:
        return None
    selected = np.random.default_rng(seed).integers(0, len(daily), size=(draws,len(daily)))
    totals = daily["sum"].to_numpy()[selected].sum(axis=1)
    counts = daily["count"].to_numpy()[selected].sum(axis=1)
    return np.quantile(totals/counts, [.025,.975]).tolist()


def _spread_features(df: pd.DataFrame) -> np.ndarray:
    price_ref = df["mid"].fillna(df["last"]).astype(float).clip(lower=1e-6)
    is_midday = df["session_window"].eq("midday").astype(float)
    return np.column_stack([np.log(price_ref.to_numpy()), is_midday.to_numpy()])


def _evaluate_bucket_split(train: pd.DataFrame, test: pd.DataFrame, granularity: str, bucket: str, *, version="v1") -> dict:
    train_b = train.loc[train["market_bucket"].eq(bucket)].copy()
    test_b = test.loc[test["market_bucket"].eq(bucket)].copy()
    n_train, n_test = len(train_b), len(test_b)
    n_train_days = int(train_b["date"].nunique()) if n_train else 0
    n_test_days = int(test_b["date"].nunique()) if n_test else 0
    n_total = n_train + n_test
    base = {
        "granularity": granularity,
        "market_bucket": bucket,
        "train_n": n_train,
        "test_n": n_test,
        "total_n": n_total,
        "train_days": n_train_days,
        "test_days": n_test_days,
        "test_clusters_tickers": int(test_b["ticker"].nunique()) if n_test else 0,
    }
    if n_train < MIN_INTERVAL_OBS:
        train_med = float(train_b["spread_bps"].median()) if n_train else None
        return base | {
            "status": "INSUFFICIENT_DATA",
            "interval_published": False,
            "train_median_bps": train_med,
            "recommended_point_bps": train_med,
            "note": f"train_n={n_train} < {MIN_INTERVAL_OBS}; interval withheld",
        }
    if n_test == 0:
        return base | {"status": "NO_TEST_OBSERVATIONS", "interval_published": False}

    y_train = train_b["spread_bps"].to_numpy(dtype=float)
    y_test = test_b["spread_bps"].to_numpy(dtype=float)
    train_med = float(np.median(y_train))
    q10, q90 = np.quantile(y_train, [0.10, 0.90])

    # Baseline median predictor + Train empirical [q10, q90]
    err_med = np.abs(y_test - train_med)
    mae_med = float(err_med.mean())
    cov_med = float(((y_test >= q10) & (y_test <= q90)).mean())

    # Causal linear shrinkage model on log(mid) + midday indicator, fit strictly on Train
    x_train, x_test = _spread_features(train_b), _spread_features(test_b)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x_train, y_train)
    pred_train = np.maximum(0.0, model.predict(x_train))
    pred_test = np.maximum(0.0, model.predict(x_test))
    resid_train = y_train - pred_train
    r10, r90 = np.quantile(resid_train, [0.10, 0.90])
    lo_mod = np.maximum(0.0, pred_test + r10)
    hi_mod = np.maximum(lo_mod, pred_test + r90)

    err_mod = np.abs(y_test - pred_test)
    mae_mod = float(err_mod.mean())
    cov_mod = float(((y_test >= lo_mod) & (y_test <= hi_mod)).mean())

    # Paired MAE reduction (median_mae - model_mae > 0 means model improves)
    test_eval = test_b.assign(diff_abs=err_med - err_mod, hit_mod=((y_test >= lo_mod) & (y_test <= hi_mod)).astype(float))
    cluster = "date" if version == "v1_1" else "ticker"
    diff_ci = (_cluster_bootstrap_ci(test_eval) if version == "v1_1" else
               _v1_cluster_bootstrap_ci(test_eval, cluster, lambda s: float(s["diff_abs"].mean())))
    mae_improves = bool(mae_mod < mae_med and diff_ci is not None and diff_ci[0] > 0)
    selected_cov = cov_mod if mae_improves else cov_med
    cov_ok = bool(COVERAGE_BAND[0] <= selected_cov <= COVERAGE_BAND[1])

    if mae_improves and cov_ok:
        status = "PASS_MODEL_WITH_INTERVAL"
    elif cov_ok:
        status = "FALLBACK_TO_CLASS_MEDIAN_WITH_INTERVAL"
    else:
        status = "POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND"

    if version == "v1_1":
        base.update(mae_bootstrap_cluster=cluster, coverage={
            "model": rate_summary(int(test_eval.hit_mod.sum()), n_test),
            "median": rate_summary(int(((y_test >= q10) & (y_test <= q90)).sum()), n_test),
            "selected": rate_summary(round(selected_cov*n_test), n_test),
        })
        base["coverage_decision"] = status
        if n_test_days < MIN_TEMPORAL_TEST_DAYS:
            status = "EXPLORATORY"
            cov_ok = False
    return base | {
        "status": status,
        "interval_published": cov_ok,
        "train_median_bps": train_med,
        "train_q10_q90_bps": [float(q10), float(q90)],
        "test_observed_median_bps": float(np.median(y_test)),
        "mae_median_bps": mae_med,
        "mae_model_bps": mae_mod,
        "mae_improvement_bps": float(mae_med - mae_mod),
        "mae_improvement_cluster_ci95": diff_ci,
        "coverage_median_80": cov_med,
        "coverage_model_80": cov_mod,
        "selected_estimator": "ridge_log_mid_window" if mae_improves else "train_class_median",
        "selected_interval_coverage_80": selected_cov,
        "note": "Temporal bootstrap by complete OOS date." if version == "v1_1" else "Test spans 1 distinct trading day (2026-11-13); cluster CI is over tickers, not multi-month time.",
    }


def evaluate_spread_blocks(frame: pd.DataFrame, *, split_cutoff: str = DEFAULT_SPLIT_CUTOFF, version="v1") -> dict:
    """Evaluate Block A across both day and session granularities with strict temporal cutoff."""
    if version not in {"v1", "v1_1"}:
        raise ValueError("UNKNOWN_FRICTION_RULES")
    if version == "v1_1" and split_cutoff < CONSUMED_HOLDOUT:
        raise ValueError("HOLDOUT_ALREADY_CONSUMED")
    results = {}
    for gran in ("day", "session"):
        dedup = deduplicate_quotes(frame, gran)
        train = dedup.loc[dedup["date"] <= split_cutoff].copy()
        test = dedup.loc[dedup["date"] > split_cutoff].copy()
        results[gran] = {b: _evaluate_bucket_split(train, test, gran, b, version=version) for b in ("Local", "SIC")}
    return {"split_cutoff_train_max": split_cutoff, "granularities": results}


def evaluate_missing_and_floors(frame: pd.DataFrame, tournament_cfg: dict | None = None) -> dict:
    """Evaluate Block B: MISSING_SIDE_NO_FILL rates and comparison vs provisional floors."""
    cfg = tournament_cfg or config("tournament")
    comm_vat = float(cfg["observed_commission_iva_bps"])
    provisional_full_spread = {
        b: round(2.0 * (float(cfg["fee_bps"][b]) - comm_vat), 4) for b in ("Local", "SIC")
    }
    by_bucket = {}
    for bucket in ("Local", "SIC"):
        sub = frame.loc[frame["market_bucket"].eq(bucket)]
        valid = sub.loc[sub["valid_two_sided"], "spread_bps"].to_numpy(dtype=float)
        miss = sub.loc[~sub["valid_two_sided"]]
        quantiles = (
            {k: float(v) for k, v in zip(("min", "p10", "p25", "p50", "p75", "p90", "max"),
                                         np.quantile(valid, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))}
            if len(valid) else {}
        )
        p75_obs = quantiles.get("p75")
        floor_val = provisional_full_spread[bucket]
        by_bucket[bucket] = {
            "total_raw_rows": int(len(sub)),
            "valid_two_sided_rows": int(len(valid)),
            "missing_side_rows": int(len(miss)),
            "missing_side_rate": float(len(miss) / len(sub)) if len(sub) else 0.0,
            "missing_reasons": miss["reason"].value_counts().to_dict(),
            "spread_quantiles_bps": quantiles,
            "provisional_floor_full_spread_bps": floor_val,
            "pct_valid_above_provisional_floor": float((valid > floor_val).mean()) if len(valid) else None,
            "observed_p75_minus_provisional_floor_bps": float(p75_obs - floor_val) if p75_obs is not None else None,
        }
    return {
        "total_raw_rows": int(len(frame)),
        "valid_two_sided_rows": int(frame["valid_two_sided"].sum()),
        "missing_side_rows": int((~frame["valid_two_sided"]).sum()),
        "by_bucket": by_bucket,
        "by_date_valid_counts": frame.groupby("date")["valid_two_sided"].sum().astype(int).to_dict(),
        "by_date_missing_counts": (~frame["valid_two_sided"]).groupby(frame["date"]).sum().astype(int).to_dict(),
    }


def load_free_ohlcv_bars(provider_probe_dir: Path, yahoo_cache_path: Path) -> pd.DataFrame:
    """Load non-flat MXN and USD OHLCV bars from archived probe JSONs and free Yahoo cache."""
    records = []
    seen = set()

    def _add(date_str: str, ticker: str, bucket: str, currency: str, o: float, h: float, l: float, c: float, v: float, src: str):
        key = (date_str, ticker, bucket, currency)
        if key in seen or min(o, h, l, c) <= 0 or h < l or v < 0:
            return
        seen.add(key)
        records.append({
            "date": date_str, "ticker": ticker, "market_bucket": bucket, "currency": currency,
            "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v),
            "available_at": f"{date_str}T22:00:00Z", "ohlc_source": src,
        })

    # 1. Local archived EODHD 1y probes first for covered Local tickers
    probe_dir = Path(provider_probe_dir)
    for fp in sorted(probe_dir.glob("eod_*.json")):
        code_raw = fp.stem.replace("eod_", "")
        compact = re.sub(r"[^A-Z0-9-]", "", code_raw.upper())
        if compact not in LOCAL_CODES:
            continue
        ticker = LOCAL_CODES[compact]
        if ticker in EXCLUDED_LOCAL_EQUITY_PROXIES:
            continue
        for bar in json.loads(fp.read_text(encoding="utf-8")):
            if bar["date"] >= "2026-09-20":
                _add(bar["date"], ticker, "Local", "MXN", bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"], fp.name)

    # 2. Cached free Yahoo Finance bars (remaining Local MXN + SIC MXN + SIC USD)
    cache = json.loads(Path(yahoo_cache_path).read_text(encoding="utf-8"))
    for key_str, meta in sorted(cache.items()):
        code_raw, bucket, currency, ysym = key_str.split("|", 3)
        ticker, mapped_bucket = canonical_ticker(code_raw)
        if mapped_bucket != bucket or ticker in EXCLUDED_LOCAL_EQUITY_PROXIES:
            continue
        for bar in meta.get("bars", []):
            _add(bar["date"], ticker, bucket, currency, bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"], f"Yahoo:{ysym}")

    return pd.DataFrame(records).sort_values(["market_bucket", "currency", "ticker", "date"]).reset_index(drop=True)


def _compute_daily_cs_ar_pairs(bars: pd.DataFrame, *, strict_hl_vol: bool) -> pd.DataFrame:
    """Compute Corwin-Schultz and Abdi-Ranaldo daily bps series per (ticker, bucket, currency)."""
    rows = []
    for (bucket, currency), group in bars.groupby(["market_bucket", "currency"], sort=True):
        sessions = pd.DatetimeIndex(sorted(group["date"].unique()))
        for ticker, sub in group.groupby("ticker", sort=True):
            f = sub.sort_values("date").drop_duplicates("date")
            aligned = f.set_index(pd.to_datetime(f["date"], format="%Y-%m-%d")).reindex(sessions)
            h = aligned["high"].to_numpy(dtype=float)
            l = aligned["low"].to_numpy(dtype=float)
            c = aligned["close"].to_numpy(dtype=float)
            v = aligned["volume"].to_numpy(dtype=float)
            if strict_hl_vol:
                bad = ~np.isfinite(h) | ~np.isfinite(l) | ~np.isfinite(c) | ~np.isfinite(v) | (h <= l) | (v <= 0)
                h, l, c = np.where(bad, np.nan, h), np.where(bad, np.nan, l), np.where(bad, np.nan, c)
            cs = corwin_schultz(h, l) * 10_000.0
            prod = _abdi_ranaldo_moments(h, l, c)
            ar_roll = pd.Series(prod).rolling(20, min_periods=20).mean().to_numpy()
            ar = 2.0 * np.sqrt(np.maximum(ar_roll, 0.0)) * 10_000.0
            for idx_pos, dt in enumerate(sessions[1:]):
                d_str = dt.strftime("%Y-%m-%d")
                prev_cs = float(cs[idx_pos - 1]) if idx_pos > 0 and np.isfinite(cs[idx_pos - 1]) else None
                prev_ar = float(ar[idx_pos - 1]) if idx_pos > 0 and np.isfinite(ar[idx_pos - 1]) else None
                rows.append({
                    "date": d_str,
                    "ticker": ticker,
                    "market_bucket": bucket,
                    "currency": currency,
                    "cs_bps": float(cs[idx_pos]) if np.isfinite(cs[idx_pos]) else None,
                    "ar_bps": float(ar[idx_pos]) if np.isfinite(ar[idx_pos]) else None,
                    "cs_lag1_bps": prev_cs,
                    "ar_lag1_bps": prev_ar,
                    "has_hl_vol": bool(np.isfinite(h[idx_pos + 1]) and h[idx_pos + 1] > l[idx_pos + 1] and v[idx_pos + 1] > 0),
                })
    return pd.DataFrame(rows)


def _match_summary(merged: pd.DataFrame, col: str, min_matched: int, min_spearman: float) -> dict:
    sub = merged.dropna(subset=[col, "spread_bps"]).copy()
    n = int(len(sub))
    if n < 3:
        return {"matched": n, "status": "OHLC_PROXY_REJECTED", "rejection_reason": "INSUFFICIENT_OVERLAP", "spearman_rho": None}
    x = sub[col].to_numpy(dtype=float)
    y = sub["spread_bps"].to_numpy(dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        rho, pval = float("nan"), None
    else:
        stat = spearmanr(x, y)
        rho, pval = float(stat.statistic), float(stat.pvalue)
    resid = y - x
    passed = bool(n >= min_matched and np.isfinite(rho) and rho >= min_spearman)
    return {
        "matched": n,
        "spearman_rho": rho if np.isfinite(rho) else None,
        "spearman_pvalue": pval,
        "proxy_median_bps": float(np.median(x)),
        "observed_median_bps": float(np.median(y)),
        "residual_median_obs_minus_proxy_bps": float(np.median(resid)),
        "residual_q10_q90_bps": [float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90))],
        "mae_raw_proxy_bps": float(np.mean(np.abs(resid))),
        "status": "PASS" if passed else "OHLC_PROXY_REJECTED",
        "rejection_reason": None if passed else ("INSUFFICIENT_MATCHED_PAIRS" if n < min_matched else "SPEARMAN_BELOW_0_50"),
    }


def evaluate_ohlc_proxies(quote_frame: pd.DataFrame, bars: pd.DataFrame, *, version="v1") -> dict:
    """Evaluate Block C using spreads.spread_estimator and CS/AR correlation against day quotes."""
    day_quotes = deduplicate_quotes(quote_frame, "day")
    day_quotes = day_quotes.loc[~day_quotes["ticker"].isin(EXCLUDED_LOCAL_EQUITY_PROXIES)].copy()
    columns = ["date", "ticker", "market_bucket", "currency", "bid", "ask", "available_at"]
    if version == "v1_1":
        columns.extend(["bid_qty", "ask_qty"])
    obs_for_spreads = day_quotes[columns].copy()
    max_q_date = str(day_quotes["date"].max()) if not day_quotes.empty else "2026-11-13"
    cutoff = f"{max_q_date}T23:59:59Z"
    if version == "v1_1":
        # A later correction cannot serve as the price available on the quote date.
        published = pd.to_datetime(bars["available_at"], utc=True, errors="raise")
        deadlines = pd.to_datetime(bars["date"] + "T23:59:59Z", utc=True, errors="raise")
        bars = bars.loc[published.le(deadlines)].copy()

    # Official spreads.py descriptive summary separating MXN-calibrated buckets from uncalibrated USD primary control
    mxn_bars = bars.loc[bars["currency"].eq("MXN")]
    usd_bars = bars.loc[bars["currency"].eq("USD")]
    estimator = _v1_descriptive_estimator if version == "v1" else spread_estimator
    spreads_py_summary = []
    if not mxn_bars.empty:
        spreads_py_summary.extend(estimator(mxn_bars, obs_for_spreads, cutoff=cutoff))
    if not usd_bars.empty:
        spreads_py_summary.extend(estimator(usd_bars, None, cutoff=cutoff))

    hl_stats = []
    for (bucket, currency), sub in bars.groupby(["market_bucket", "currency"], sort=True):
        frac = float(((sub["high"] > sub["low"]) & (sub["volume"] > 0)).mean())
        hl_stats.append({"market_bucket": bucket, "currency": currency, "bars": int(len(sub)), "frac_h_gt_l_and_vol_gt_0": frac})

    out = {"spreads_py_summary": spreads_py_summary, "bar_liquidity_stats": hl_stats, "variants": {}}
    for variant, strict_flag in (("strict_hl_vol_filtered", True), ("raw_unfiltered_bars", False)):
        proxies = _compute_daily_cs_ar_pairs(bars, strict_hl_vol=strict_flag)
        by_group = {}
        groups = () if proxies.empty else proxies.groupby(["market_bucket", "currency"], sort=True)
        for (bucket, currency), prox_sub in groups:
            merged_same = day_quotes.loc[day_quotes["market_bucket"].eq(bucket)].merge(
                prox_sub, on=["date", "ticker", "market_bucket"], how="inner"
            )
            by_group[f"{bucket}|{currency}"] = {
                "CORWIN_SCHULTZ": _match_summary(merged_same, "cs_bps", MIN_OHLC_MATCHED, MIN_SPEARMAN),
                "ABDI_RANALDO": _match_summary(merged_same, "ar_bps", MIN_OHLC_MATCHED, MIN_SPEARMAN),
                "CORWIN_SCHULTZ_CAUSAL_LAG1": _match_summary(merged_same, "cs_lag1_bps", MIN_OHLC_MATCHED, MIN_SPEARMAN),
                "ABDI_RANALDO_CAUSAL_LAG1": _match_summary(merged_same, "ar_lag1_bps", MIN_OHLC_MATCHED, MIN_SPEARMAN),
            }
        out["variants"][variant] = by_group
    if version == "v1_1":
        # The family is fixed even if a whole segment or timing variant is absent.
        family = [out["variants"][variant].get(segment, {}).get(method)
                  for variant in ("strict_hl_vol_filtered", "raw_unfiltered_bars")
                  for segment in ("Local|MXN", "SIC|MXN", "SIC|USD")
                  for method in ("CORWIN_SCHULTZ", "ABDI_RANALDO",
                                 "CORWIN_SCHULTZ_CAUSAL_LAG1", "ABDI_RANALDO_CAUSAL_LAG1")]
        for test, adjusted in zip(family, holm([t.get("spearman_pvalue") if t else None for t in family]), strict=True):
            if test is not None:
                test["holm_pvalue"] = adjusted
                test["adopted"] = False
                if test["status"] == "PASS":
                    test["status"] = "EXPLORATORY"
        out["holm_family_size"] = len(family)
    return out


def _parse_es_date(text: str) -> str:
    day, mon, year = text.strip().split("/")
    return f"{year}-{_MONTHS_ES[mon.upper()]}-{int(day):02d}"


def _build_raw_close_lookup(raw_path: Path, sibolsa_close_view_path: Path | None) -> tuple[dict[tuple[str, str], tuple[float, str]], str, str | None]:
    raw_df = pd.read_csv(raw_path, usecols=["emisora", "serie", "fecha", "precio"])
    ident = (raw_df["emisora"].astype(str).str.strip() + " " + raw_df["serie"].fillna("").astype(str).str.strip()).str.strip()
    iso_dates = pd.to_datetime(raw_df["fecha"], format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    raw_df = raw_df.assign(iso_date=iso_dates, compact_code=ident.str.replace(r"[^A-Z0-9-]", "", regex=True).str.upper())
    target_dates = {"2026-10-06", "2026-10-14", "2026-10-16", "2026-10-23", "2026-11-03", "2026-11-06"}
    sub = raw_df.loc[raw_df["iso_date"].isin(target_dates)]
    lookup: dict[tuple[str, str], tuple[float, str]] = {}
    for row in sub.itertuples(index=False):
        try:
            ticker, _ = canonical_ticker(row.compact_code)
        except ValueError:
            continue
        lookup[(row.iso_date, ticker)] = (float(row.precio), "ACTINVER_RAW_CLOSE")

    sb_sha = None
    if sibolsa_close_view_path is not None and Path(sibolsa_close_view_path).exists():
        sb_sha = sha(sibolsa_close_view_path)
        sb_df = pd.read_csv(sibolsa_close_view_path, usecols=["date", "ticker", "close"])
        sb_sub = sb_df.loc[sb_df["date"].isin(target_dates)]
        for row in sb_sub.itertuples(index=False):
            try:
                ticker, _ = canonical_ticker(row.ticker)
            except ValueError:
                continue
            lookup.setdefault((str(row.date), ticker), (float(row.close), "SIBOLSA_CLOSE_VIEW_FALLBACK"))
    return lookup, sha(raw_path), sb_sha


def _summarize_fill_groups(df: pd.DataFrame, group_col: str) -> dict:
    summary = {}
    for key, grp in df.groupby(group_col, sort=True):
        m = grp["signed_vs_raw_close_bps"].dropna().to_numpy(dtype=float)
        summary[str(key)] = {
            "fills": int(len(grp)),
            "gross_mxn": float(grp["gross_mxn"].sum()),
            "signed_mean_bps": float(m.mean()) if len(m) else None,
            "signed_median_bps": float(np.median(m)) if len(m) else None,
            "abs_median_bps": float(np.median(np.abs(m))) if len(m) else None,
        }
    return summary


def audit_real_fills(
    movements_path: Path,
    raw_path: Path,
    sibolsa_close_view_path: Path | None = None,
) -> dict:
    """Evaluate Block D: Reconcile all 202 fills and compare against same-day RAW closes."""
    mov_sha = sha(movements_path)
    payload = json.loads(Path(movements_path).read_text(encoding="utf-8"))
    rows_raw = payload["rows"]
    lookup, raw_sha, sb_sha = _build_raw_close_lookup(raw_path, sibolsa_close_view_path)

    parsed = []
    missing_refs = []
    for row in rows_raw:
        date_es, time_hhmm, folio, raw_sym, side, qty_s, px_s, comm_s, vat_s, net_s = row
        iso_date = _parse_es_date(date_es)
        ticker, bucket = canonical_ticker(raw_sym)
        qty = float(str(qty_s).replace(",", ""))
        px = _parse_number(px_s)
        comm = float(str(comm_s).replace("$", "").replace(",", ""))
        vat = float(str(vat_s).replace("$", "").replace(",", ""))
        net = float(str(net_s).replace("$", "").replace(",", ""))
        gross = qty * px
        expected_net = gross + comm + vat if side == "COMPRA" else gross - comm - vat
        net_err = abs(net - expected_net)
        ref = lookup.get((iso_date, ticker))
        if ref is None:
            missing_refs.append((iso_date, ticker))
            ref_close, ref_src = None, "MISSING"
            signed_bps, abs_bps = None, None
        else:
            ref_close, ref_src = ref
            sign = 1.0 if side == "COMPRA" else -1.0
            signed_bps = sign * (px - ref_close) / ref_close * 10_000.0
            abs_bps = abs(px - ref_close) / ref_close * 10_000.0
        parsed.append({
            "date": iso_date,
            "time_cdmx": time_hhmm,
            "folio": folio,
            "ticker": ticker,
            "market_bucket": bucket,
            "side": side,
            "qty": qty,
            "gross_mxn": gross,
            "fill_price_mxn": px,
            "commission_mxn": comm,
            "vat_mxn": vat,
            "net_mxn": net,
            "arithmetic_err_mxn": net_err,
            "comm_vat_bps": (comm + vat) / gross * 10_000.0,
            "raw_close_mxn": ref_close,
            "reference_source": ref_src,
            "signed_vs_raw_close_bps": signed_bps,
            "abs_vs_raw_close_bps": abs_bps,
        })

    df = pd.DataFrame(parsed)
    matched_df = df.dropna(subset=["signed_vs_raw_close_bps"])
    by_date = _summarize_fill_groups(df, "date")
    by_bucket = _summarize_fill_groups(df, "market_bucket")
    by_side = _summarize_fill_groups(df, "side")

    total_gross = float(df["gross_mxn"].sum())
    total_fee = float((df["commission_mxn"] + df["vat_mxn"]).sum())
    signed_all = matched_df["signed_vs_raw_close_bps"].to_numpy(dtype=float)
    oct6_count = int(df["date"].eq("2026-10-06").sum())
    return {
        "status": "PASS" if len(df) == len(rows_raw) and not missing_refs and df["arithmetic_err_mxn"].max() <= 0.02 else "FAIL",
        "reference_kind": "SAME_DAY_RAW_CLOSE_NOT_MIDPOINT",
        "fills_total": int(len(df)),
        "fills_matched_raw_close": int(len(matched_df)),
        "fills_by_source": df["reference_source"].value_counts().to_dict(),
        "missing_references": missing_refs,
        "max_arithmetic_err_mxn": float(df["arithmetic_err_mxn"].max()),
        "total_gross_mxn": total_gross,
        "total_commission_plus_vat_mxn": total_fee,
        "value_weighted_commission_vat_bps": float(total_fee / total_gross * 10_000.0),
        "signed_vs_raw_close_mean_bps": float(signed_all.mean()) if len(signed_all) else None,
        "signed_vs_raw_close_median_bps": float(np.median(signed_all)) if len(signed_all) else None,
        "signed_vs_raw_close_q10_q90_bps": [float(np.quantile(signed_all, 0.10)), float(np.quantile(signed_all, 0.90))] if len(signed_all) else None,
        "abs_vs_raw_close_median_bps": float(np.median(np.abs(signed_all))) if len(signed_all) else None,
        "by_date": by_date,
        "by_bucket": by_bucket,
        "by_side": by_side,
        "concentration_warning": f"{oct6_count}/{len(df)} fills occurred on 2026-10-06; no simultaneous bid/ask capture exists before 2026-11-07.",
        "inputs_sha256": {
            "movimientos_observados.json": mov_sha,
            "market_data_raw.csv": raw_sha,
            "prices_sibolsa_close_view.csv": sb_sha,
        },
    }


def run_friction_evidence_v1(
    *,
    legacy_dir: Path,
    provider_probe_dir: Path,
    yahoo_cache_path: Path,
    prereg_path: Path,
    expected_prereg_sha256: str = PREREGISTRATION_SHA256,
) -> dict:
    """Verify preregistration SHA-256 and execute Blocks A-D end-to-end."""
    actual_prereg_sha = sha(prereg_path)
    if actual_prereg_sha != expected_prereg_sha256.lower():
        raise ValueError(f"PREREGISTRATION_SHA256_MISMATCH:{actual_prereg_sha}")

    quotes_df, quote_shas = load_quote_captures(legacy_dir)
    bars_df = load_free_ohlcv_bars(provider_probe_dir, yahoo_cache_path)
    block_a = evaluate_spread_blocks(quotes_df)
    block_b = evaluate_missing_and_floors(quotes_df)
    block_c = evaluate_ohlc_proxies(quotes_df, bars_df)
    block_d = audit_real_fills(
        Path(legacy_dir) / "final-official-ranking-20261117" / "movimientos_observados.json",
        Path(legacy_dir) / "daily-2026-11-13-1101" / "raw" / "market_data_raw.csv",
        Path(legacy_dir) / "contrast-2026-10-28-1dsbcr3n" / "inputs" / "prices_sibolsa_close_view.csv",
    )
    return {
        "protocol": "FRICTION_EXECUTION_V1",
        "budget_usd": 0,
        "preregistration": {
            "path": prereg_path.name,
            "sha256": actual_prereg_sha,
        },
        "source_sha256": quote_shas | {"yahoo_ohlcv_cache.json": sha(yahoo_cache_path)},
        "prohibited_claims_acknowledged": [
            "NO_ALPHA_OR_SHARPE_ON_FREE_DATA",
            "NO_EXTRAPOLATION_BEYOND_SMALL_RETO_ACCOUNT_SIZES",
            "NO_FILL_VS_RAW_CLOSE_CONFLATED_WITH_INTRADAY_MIDPOINT_SLIPPAGE",
            "NO_MULTI_MONTH_SPREAD_GENERALIZATION_FROM_5_DAYS",
        ],
        "block_a_spread_models": block_a,
        "block_b_missing_and_floors": block_b,
        "block_c_ohlc_proxies": block_c,
        "block_d_fills_vs_raw_close": block_d,
    }


def prospective_evidence(root, capture_specs, cutoff, prereg, bars_path=None):
    """Run preregistered diagnostics on explicitly supplied future observations."""
    from datetime import date
    if sha(prereg) != V1_1_SHA256:
        raise ValueError("PREREGISTRATION_SHA256_MISMATCH")
    cutoff = date.fromisoformat(cutoff).isoformat()
    specs = json.loads(Path(capture_specs).read_bytes())
    for day, window, timestamp, path in specs:
        if date.fromisoformat(day).isoformat() != day or window not in {"audit","midday","close"}:
            raise ValueError("INVALID_CAPTURE_SPEC")
    if cutoff < CONSUMED_HOLDOUT:
        raise ValueError("HOLDOUT_ALREADY_CONSUMED")
    if not any(row[0] > cutoff for row in specs):
        raise ValueError("NEW_CAPTURE_DAYS_REQUIRED")
    if len({row[3] for row in specs}) != len(specs):
        raise ValueError("DUPLICATE_CAPTURE_PATH")
    quotes, hashes = load_quote_captures(root, specs, strict=True)
    if quotes.empty or not quotes.date.gt(cutoff).any():
        raise ValueError("NEW_CAPTURE_DAYS_REQUIRED")
    b = evaluate_missing_and_floors(quotes)
    for row in b["by_bucket"].values():
        rate = rate_summary(row["missing_side_rows"], row["total_raw_rows"])
        row.update(missing_side_rate=rate["rate"], missing_side_uncertainty=rate)
    report = {"protocol": "v1_1", "preregistration_sha256": V1_1_SHA256,
              "capture_specs_sha256": sha(capture_specs), "source_sha256": hashes,
              "block_a": evaluate_spread_blocks(quotes, split_cutoff=cutoff, version="v1_1"),
              "block_b": b}
    if bars_path is not None:
        bars = pd.read_csv(bars_path)
        oos = quotes.loc[quotes.date.gt(cutoff)]
        c = evaluate_ohlc_proxies(oos, bars.loc[bars.date.le(oos.date.max())], version="v1_1")
        report.update(block_c=c, bars_sha256=sha(bars_path))
    return report
