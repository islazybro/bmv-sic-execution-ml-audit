"""Synthetic unit tests for pre-registered friction and execution audit."""
from datetime import date, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reto_quant_v2.friction_evidence import (
    audit_real_fills,
    canonical_ticker,
    deduplicate_quotes,
    evaluate_missing_and_floors,
    evaluate_ohlc_proxies,
    evaluate_spread_blocks,
    run_friction_evidence_v1,
)

TOOL = Path(__file__).resolve().parents[1] / "tools" / "friction_evidence.py"
spec = importlib.util.spec_from_file_location("friction_evidence_tool", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def _synth_quotes(n_train_per_bucket: int = 40, n_test_per_bucket: int = 20, *, slope_log_mid: float = 0.0) -> pd.DataFrame:
    rows = []
    train_dates = ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12"]
    local_pool = ["WALMEX", "AC", "GCC", "GENTERA", "FEMSA UBD", "FUNO 11", "CHDRAUIB", "PINFRA", "KOF UBL", "SIGMAF A"]
    sic_pool = ["AAPL", "MSFT", "JPM", "KO", "V", "MA", "BRKB", "ABBV", "XOM", "FSLR"]
    # Exact symmetric offsets matching length-10 grid -> Train [q10, q90] hits exact 80% on 20-row Test
    offsets = [-5.0, -3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    for bucket, pool, base_bps in (("Local", local_pool, 20.0), ("SIC", sic_pool, 60.0)):
        for idx in range(n_train_per_bucket + n_test_per_bucket):
            is_test = idx >= n_train_per_bucket
            pos = idx - n_train_per_bucket if is_test else idx
            dte = "2026-11-13" if is_test else train_dates[pos % len(train_dates)]
            win = "midday" if ((pos < len(pool)) if is_test else (pos < 20)) else "close"
            tkr = pool[pos % len(pool)]
            mid = (20.0 + (pos % 10) * 100.0) if slope_log_mid != 0.0 else 100.0
            noise = offsets[pos % len(offsets)] * 0.6 if slope_log_mid != 0.0 else offsets[(pos // 2) % len(offsets)]
            spread = max(2.0, base_bps + slope_log_mid * (np.log(mid) - 5.0) + noise)
            half = mid * (spread / 10_000.0) / 2.0
            rows.append({
                "date": dte,
                "session_window": win,
                "ticker": tkr,
                "raw_symbol": tkr,
                "market_bucket": bucket,
                "currency": "MXN",
                "last": mid,
                "bid": mid - half,
                "ask": mid + half,
                "bid_qty": 100.0,
                "ask_qty": 100.0,
                "mid": mid,
                "spread_bps": spread,
                "valid_two_sided": True,
                "fill_state": "ADMITTED",
                "reason": "VALID_TWO_SIDED",
                "available_at": f"{dte}T{'17:15:00' if win == 'midday' else '21:15:00'}Z",
                "source_file": "synth.json",
                "row_order": idx,
            })
    return pd.DataFrame(rows)


def test_canonical_ticker_separates_asterisk_without_misclassification():
    assert canonical_ticker("WALMEX *") == ("WALMEX", "Local")
    assert canonical_ticker("AC *") == ("AC", "Local")
    assert canonical_ticker("AAPL *") == ("AAPL", "SIC")
    assert canonical_ticker("BRK-B") == ("BRKB", "SIC")
    assert canonical_ticker("FIBRAMQ12") == canonical_ticker("FIBRAMQ 12")
    assert canonical_ticker("CHDRAUI B") == canonical_ticker("CHDRAUIB")
    with pytest.raises(ValueError, match="UNKNOWN_TICKER_BUCKET"):
        canonical_ticker("UNKNOWN_XYZ")


def test_deduplication_prefers_close_over_midday_and_earliest_in_session():
    df = pd.DataFrame([
        {"date": "2026-11-09", "session_window": "midday", "ticker": "WALMEX", "market_bucket": "Local",
         "currency": "MXN", "bid": 50.0, "ask": 50.1, "mid": 50.05, "spread_bps": 19.98, "valid_two_sided": True,
         "available_at": "2026-11-09T17:25:00Z", "row_order": 1},
        {"date": "2026-11-09", "session_window": "midday", "ticker": "WALMEX", "market_bucket": "Local",
         "currency": "MXN", "bid": 50.0, "ask": 50.05, "mid": 50.025, "spread_bps": 9.99, "valid_two_sided": True,
         "available_at": "2026-11-09T17:10:00Z", "row_order": 2},
        {"date": "2026-11-09", "session_window": "close", "ticker": "WALMEX", "market_bucket": "Local",
         "currency": "MXN", "bid": 50.0, "ask": 50.2, "mid": 50.1, "spread_bps": 39.92, "valid_two_sided": True,
         "available_at": "2026-11-09T21:10:00Z", "row_order": 0},
    ])
    sess = deduplicate_quotes(df, "session")
    day = deduplicate_quotes(df, "day")
    assert len(sess) == 2
    assert sess.loc[sess["session_window"].eq("midday"), "spread_bps"].iloc[0] == pytest.approx(9.99)
    assert len(day) == 1
    assert day["session_window"].iloc[0] == "close"


def test_block_a_enforces_min_30_insufficient_data_and_interval_calibration():
    small_df = _synth_quotes(n_train_per_bucket=18, n_test_per_bucket=8)
    res_small = evaluate_spread_blocks(small_df)
    assert res_small["granularities"]["session"]["Local"]["status"] == "INSUFFICIENT_DATA"
    assert res_small["granularities"]["session"]["Local"]["interval_published"] is False

    large_df = _synth_quotes(n_train_per_bucket=40, n_test_per_bucket=20)
    res_large = evaluate_spread_blocks(large_df)
    loc = res_large["granularities"]["session"]["Local"]
    assert loc["status"] == "FALLBACK_TO_CLASS_MEDIAN_WITH_INTERVAL"
    assert loc["interval_published"] is True
    assert 0.70 <= loc["selected_interval_coverage_80"] <= 0.90

    signal_df = _synth_quotes(n_train_per_bucket=40, n_test_per_bucket=20, slope_log_mid=-6.0)
    loc_mod = evaluate_spread_blocks(signal_df)["granularities"]["session"]["Local"]
    assert loc_mod["status"] == "PASS_MODEL_WITH_INTERVAL"
    assert loc_mod["interval_published"] is True and loc_mod["mae_improvement_bps"] > 0

    # Shift test far away so 80% coverage drops below 0.70 -> must withhold interval
    shifted = large_df.copy()
    shifted.loc[shifted["date"].eq("2026-11-13"), "spread_bps"] += 500.0
    res_bad_cov = evaluate_spread_blocks(shifted)
    assert res_bad_cov["granularities"]["session"]["Local"]["status"] == "POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND"
    assert res_bad_cov["granularities"]["session"]["Local"]["interval_published"] is False


def test_block_b_missing_side_reasons_and_provisional_floor_metrics():
    df = pd.DataFrame([
        {"date": "2026-11-09", "market_bucket": "Local", "valid_two_sided": True, "spread_bps": 12.0, "reason": "VALID_TWO_SIDED"},
        {"date": "2026-11-09", "market_bucket": "Local", "valid_two_sided": False, "spread_bps": None, "reason": "NO_ASK"},
        {"date": "2026-11-10", "market_bucket": "SIC", "valid_two_sided": True, "spread_bps": 180.0, "reason": "VALID_TWO_SIDED"},
        {"date": "2026-11-10", "market_bucket": "SIC", "valid_two_sided": False, "spread_bps": None, "reason": "ZERO_SIZE"},
    ])
    out = evaluate_missing_and_floors(df)
    assert out["missing_side_rows"] == 2
    assert out["by_bucket"]["Local"]["missing_reasons"] == {"NO_ASK": 1}
    assert out["by_bucket"]["SIC"]["missing_reasons"] == {"ZERO_SIZE": 1}
    assert out["by_bucket"]["Local"]["pct_valid_above_provisional_floor"] == 1.0


def test_block_c_separates_usd_warning_and_rejects_flat_or_uninformative_proxies():
    dates = [(date(2026, 9, 25) + timedelta(days=i)) for i in range(45) if (date(2026, 9, 25) + timedelta(days=i)).weekday() < 5]
    bar_rows = []
    quote_rows = []
    # Construct 4 Local tickers across 5 days -> 20 pairs where wide H-L matches wide spread
    local_specs = [("WALMEX", 0.002, 10.0), ("AC", 0.006, 25.0), ("GCC", 0.015, 55.0), ("PINFRA", 0.030, 120.0)]
    for d in dates:
        ds = d.isoformat()
        for tkr, amp, sp in local_specs:
            # Make consecutive 2-day H/L vary monotonically across tickers so Corwin-Schultz preserves rank
            wobble = 1.0 + (0.4 if d.day % 2 == 0 else 0.1)
            lo = 100.0 * (1.0 - amp * wobble)
            hi = 100.0 * (1.0 + amp * wobble)
            bar_rows.append({"date": ds, "ticker": tkr, "market_bucket": "Local", "currency": "MXN",
                             "open": 100.0, "high": hi, "low": lo, "close": 100.0, "volume": 1000.0,
                             "available_at": f"{ds}T22:00:00Z"})
        # Add flat SIC MXN (H==L) and active SIC USD primary
        bar_rows.append({"date": ds, "ticker": "ROKU", "market_bucket": "SIC", "currency": "MXN",
                         "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0.0,
                         "available_at": f"{ds}T22:00:00Z"})
        bar_rows.append({"date": ds, "ticker": "AAPL", "market_bucket": "SIC", "currency": "USD",
                         "open": 200.0, "high": 204.0, "low": 198.0, "close": 201.0, "volume": 5000.0,
                         "available_at": f"{ds}T22:00:00Z"})

    for d in dates[-5:]:
        ds = d.isoformat()
        for idx, (tkr, _, sp) in enumerate(local_specs):
            quote_rows.append({
                "date": ds, "session_window": "close", "ticker": tkr, "market_bucket": "Local",
                "currency": "MXN", "bid": 100.0, "ask": 100.0 * (1 + sp / 10_000.0),
                "spread_bps": sp + idx * 0.1, "valid_two_sided": True, "available_at": f"{ds}T21:15:00Z", "row_order": idx,
            })
        quote_rows.append({
            "date": ds, "session_window": "close", "ticker": "ROKU", "market_bucket": "SIC",
            "currency": "MXN", "bid": 100.0, "ask": 102.0, "spread_bps": 198.0,
            "valid_two_sided": True, "available_at": f"{ds}T21:15:00Z", "row_order": 99,
        })

    out = evaluate_ohlc_proxies(pd.DataFrame(quote_rows), pd.DataFrame(bar_rows))
    usd_entries = [row for row in out["spreads_py_summary"] if row["currency_basis"] == "USD"]
    assert usd_entries and all("PRIMARY_USD_WITHOUT_OBSERVED_SIC_PREMIUM" in row["warnings"] for row in usd_entries)
    local_cs = out["variants"]["strict_hl_vol_filtered"]["Local|MXN"]["CORWIN_SCHULTZ"]
    assert local_cs["matched"] == 20 and local_cs["spearman_rho"] >= 0.50 and local_cs["status"] == "PASS"
    sic_mxn_cs = out["variants"]["strict_hl_vol_filtered"]["SIC|MXN"]["CORWIN_SCHULTZ"]
    assert sic_mxn_cs["status"] == "OHLC_PROXY_REJECTED"


def test_block_d_reconciles_fills_and_flags_signed_cost_vs_raw_close(tmp_path):
    mov_path = tmp_path / "movs.json"
    raw_path = tmp_path / "raw.csv"
    mov_path.write_text(json.dumps({
        "rows": [
            ["06/OCT/2026", "15:54", "1", "WALMEX *", "COMPRA", "10", "$101.00", "$1.01", "$0.16", "$1,011.17"],
            ["06/NOV/2026", "13:30", "2", "ACTINVR B", "VENTA", "1", "$20.00", "$0.02", "$0.00", "$19.98"],
        ]
    }), encoding="utf-8")
    pd.DataFrame([
        {"emisora": "WALMEX", "serie": "*", "fecha": "06/10/2026", "precio": 100.0},
        {"emisora": "ACTINVR", "serie": "B", "fecha": "06/11/2026", "precio": 20.5},
    ]).to_csv(raw_path, index=False)

    res = audit_real_fills(mov_path, raw_path)
    assert res["status"] == "PASS"
    assert res["fills_total"] == 2 and res["fills_matched_raw_close"] == 2
    assert res["signed_vs_raw_close_mean_bps"] > 0
    assert res["reference_kind"] == "SAME_DAY_RAW_CLOSE_NOT_MIDPOINT"


def test_preregistration_hash_mismatch_and_exclusive_output_rejected(tmp_path):
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# tampered\n", encoding="utf-8")
    yahoo_cache = tmp_path / "yahoo.json"
    yahoo_cache.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PREREGISTRATION_SHA256_MISMATCH"):
        run_friction_evidence_v1(
            legacy_dir=tmp_path,
            provider_probe_dir=tmp_path,
            yahoo_cache_path=yahoo_cache,
            prereg_path=prereg,
            expected_prereg_sha256=hashlib.sha256(b"expected").hexdigest(),
        )
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        tool.main(["--legacy-dir", str(tmp_path), "--out", str(out), "--prereg", str(prereg),
                   "--prereg-sha256", hashlib.sha256(prereg.read_bytes()).hexdigest(),
                   "--yahoo-cache", str(yahoo_cache), "--provider-probe-dir", str(tmp_path)])
