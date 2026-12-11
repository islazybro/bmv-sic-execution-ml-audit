"""Independent regression oracles for the archived probes and prospective rules."""
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

from reto_quant_v2.bar_history import partition_listing_bars, price_source
from reto_quant_v2.backtest import cost_sensitivity
from reto_quant_v2.cli import main
from reto_quant_v2.friction_evidence import (
    _cluster_bootstrap_ci, _evaluate_bucket_split, load_quote_captures, prospective_evidence,
)
from reto_quant_v2.friction_ml import FrictionModel
from reto_quant_v2.friction_report import ARTIFACTS, render
from reto_quant_v2.friction_stats import holm
from reto_quant_v2.spreads import spread_estimator


ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "runs" / "provider_probe"


def probe(name):
    return json.loads((PROBES / (name + ".json")).read_bytes())


@pytest.mark.skipif(not PROBES.exists(), reason="Optional local EODHD vendor probes excluded from repository")
@pytest.mark.parametrize("name,last,n,price,flat_tail", [
    ("eod_alfaa","2026-01-02",31,15.64,8),
    ("eod_terra13","2026-02-25",68,37.35,5),
    ("eod_walmex","2026-11-13",249,54.88,0),
    ("eod_nflx_mx","2026-11-13",249,1155.5699,0),
    ("eod_nflx_us","2026-11-13",250,62.15,0),
    ("demo_vti_eod","2026-11-13",6403,371.11,0),
])
def test_native_listing_rows_are_conserved(name,last,n,price,flat_tail):
    rows = probe(name)
    parts = partition_listing_bars(rows, last)
    assert len(parts["LISTED"]) == n
    assert parts["LISTED"] == rows and not parts["PHANTOM"] and not parts["OUT_OF_VALIDITY_ANOMALY"]
    assert rows[-1]["date"] == last and rows[-1]["close"] == price
    if flat_tail:
        assert all(row["volume"] == 0 and row["high"] == row["low"] == price for row in rows[-flat_tail:])
    assert rows[-flat_tail-1]["volume"] > 0


@pytest.mark.skipif(not PROBES.exists(), reason="Optional local EODHD vendor probes excluded from repository")
def test_catalogue_is_not_a_proxy_for_price_basis():
    active = {r["Code"]:r for r in probe("eodhd_mx_active")}
    delisted = {r["Code"]:r for r in probe("eodhd_mx_delisted")}
    assert active["NFLX"]["Isin"] is None and active["VTI"]["Isin"] == "US9229087690"
    for symbol, isin in [("ALFAA","MXP000511016"),("TERRA13","MXCFTE0B0005")]:
        assert delisted[symbol]["Isin"] == isin
        assert price_source("Local",delisted[symbol]["Currency"]) == "BMV_MXN"
    assert active["WALMEX"]["Isin"] == "MX01WA000038"
    assert price_source("Local",active["WALMEX"]["Currency"]) == "BMV_MXN"
    assert price_source("SIC",active["NFLX"]["Currency"]) == "SIC_MXN"
    assert price_source("SIC","USD") == "PRIMARY_USD_X_FIX"
    with pytest.raises(ValueError,match="UNSUPPORTED_PRICE_BASIS"):
        price_source("Local","USD")


def test_post_listing_disposition_requires_exact_terminal_anchor():
    base = {"date":"2026-01-02","open":9,"low":9,"high":9,"close":9,"volume":0}
    tail = dict(base,date="2026-01-05")
    rows = [base,tail,dict(tail,date="2026-01-06",volume=1),
            dict(tail,date="2026-01-07",close=8),dict(tail,date="2026-01-08",open=8)]
    saved = deepcopy(rows)
    parts = partition_listing_bars(rows,base["date"])
    assert rows == saved
    assert parts == {"LISTED":rows[:1], "PHANTOM":rows[1:2], "OUT_OF_VALIDITY_ANOMALY":rows[2:]}
    assert partition_listing_bars([tail],base["date"])["OUT_OF_VALIDITY_ANOMALY"] == [tail]


def test_cluster_resampling_preserves_daily_shocks_and_requires_two_dates():
    first = pd.DataFrame({"date":["2030-01-01"]*60, "ticker":list(range(60)), "diff_abs":[-3.]*60})
    assert _cluster_bootstrap_ci(first) is None
    sample = pd.concat([first,pd.DataFrame([{"date":"2030-01-02","ticker":0,"diff_abs":7.}])])
    assert _cluster_bootstrap_ci(sample) == [-3.,7.]
    assert holm([.04,.01,None,.03]) == pytest.approx([.09,.04,None,.09])


def test_one_day_never_passes_even_with_perfect_support():
    train = pd.DataFrame({"date":["2030-01-01"]*40, "ticker":[str(i) for i in range(40)],
                          "session_window":"midday","market_bucket":"Local","spread_bps":list(range(40)),
                          "mid":100., "last":100.})
    test = train.assign(date="2030-01-02")
    r = _evaluate_bucket_split(train,test,"session","Local",version="v1_1")
    assert r["status"] == "EXPLORATORY" and r["interval_published"] is False
    assert r["mae_bootstrap_cluster"] == "date" and r["mae_improvement_cluster_ci95"] is None
    assert r["coverage"]["median"]["hits"] == 32
    assert r["coverage"]["median"]["wilson_ci95"] == pytest.approx([.65242694,.89500010],abs=1e-5)


def test_censored_quotes_and_filtered_bars_are_accounted_for(tmp_path):
    path = tmp_path / "quotes.json"
    template = {"ticker":"WALMEX","bid":10,"ask":11,"bid_qty":5,"ask_qty":5}
    specs = [["2030-01-02","close","2030-01-02T22:00:00Z",path.name]]
    path.write_text(json.dumps({"rows":[template,dict(template,bid_qty=0),
                                       dict(template,ask=None),dict(template,ask_qty=None)]}))
    df,_ = load_quote_captures(tmp_path,specs,strict=True)
    assert list(df.reason) == ["VALID_TWO_SIDED","ZERO_SIZE","NO_ASK","MISSING_SIZE"]
    assert df.spread_bps.isna().sum() == 3
    bars = pd.DataFrame({"date":["2030-01-01","2030-01-02","2030-01-03"], "ticker":"WALMEX",
                         "market_bucket":"Local","currency":"MXN","low":10,"close":10,"high":[11,10,11],"volume":[1,4,0]})
    for row in spread_estimator(bars,df):
        assert row["status"] == "REJECTED" and row["point_bps"] is None
        assert (row["usable_bars"],row["rejected_bars"],row["missing_or_invalid_quotes"]) == (1,2,3)
    for currency in ("USD","MXN"):
        rows = spread_estimator(bars.assign(market_bucket="SIC",currency=currency))
        assert [r["status"] for r in rows] == ["REJECTED","NOT_ADOPTED" if currency=="MXN" else "REJECTED"]
    prereg = ROOT/"docs/PREREGISTRO_FRICCION_EJECUCION_V1_1.md"
    spec_file = tmp_path/"specs.json"
    spec_file.write_text(json.dumps(specs))
    out = prospective_evidence(tmp_path,spec_file,"2030-01-01",prereg)
    assert out["block_b"]["by_bucket"]["Local"]["missing_side_uncertainty"]["hits"] == 3
    with pytest.raises(ValueError,match="HOLDOUT_ALREADY_CONSUMED"):
        prospective_evidence(tmp_path,spec_file,"2026-11-12",prereg)
    with pytest.raises(ValueError,match="NEW_CAPTURE_DAYS_REQUIRED"):
        prospective_evidence(tmp_path,spec_file,"2030-01-02",prereg)


def test_empirical_uses_only_past_and_counts_missing_sides_separately():
    class Panel:
        def friction_at(self, i):
            assert i < 2, "future quote consumed"
            return {"A": (1,1,1,1,0,"MISSING_SIDE_NO_FILL",None,"Local") if i == 0 else
                         (1,2,1,1,1,"ADMITTED",10,"Local"),
                    "B": (1,2,1,1,1,"ADMITTED",30,"SIC")}
    r = FrictionModel(Panel(),min_samples=2).predict(2)
    assert r["probabilities"] == {"A":.5,"B":1}
    local = r["by_bucket"]["Local"]
    assert local["missing_side"]["wilson_ci95"] == pytest.approx([.0945312,.9054688])
    assert local["bars_excluded_from_ohlc"] == 1
    assert local["conditional_spread_quantiles_bps"] == {"p50":10,"p75":10,"p90":10}
    assert r["by_bucket"]["SIC"]["missing_side"]["hits"] == 0


def test_cost_audit_reprices_fixed_notional_and_preserves_ties():
    evidence = {b:{"provisional_floor_full_spread_bps":0,"spread_quantiles_bps":{"p50":20,"p75":60,"p90":100}}
                for b in ("Local","SIC")}
    strategies = {name:{"floor_return":ret,"two_sided_turnover_per_capital":{"Local":turn,"SIC":0}}
                  for name,ret,turn in [("kappa_zero",.012,2),("ml",.012,2),("defensive_15",.01,0)]}
    audit = cost_sensitivity([{"strategies":strategies}],evidence)
    assert len(audit["scenarios"]) == 16
    assert audit["scenarios"][0]["order_preserved"] is True
    last = audit["scenarios"][-1]
    assert last["mean_net_returns"] == pytest.approx({"defensive_15":.01,"ml":.002,"kappa_zero":.002})
    assert last["order_preserved"] is False and last["pairwise_order"]["kappa_zero/ml"] == 0


def test_report_is_data_driven_and_does_not_change_sealed_inputs(tmp_path):
    audit, e = [json.loads((ROOT/"artifacts"/name).read_bytes()) for name in ARTIFACTS]
    output = tmp_path/"report.md"
    assert main(["friction-report","--artifacts",str(ROOT/"artifacts"),"--out",str(output)]) == 0
    raw = output.read_bytes()
    assert main(["friction-report","--artifacts",str(ROOT/"artifacts"),"--out",str(output)]) == 0
    assert output.read_bytes() == raw
    s = raw.decode()
    assert "13/18 = 72.22%, IC Wilson 95% [49.1%, 87.5%]" in s and "EXPLORATORY" in s
    assert "con esta muestra no se puede detectar un IC de Spearman menor a ~0.058" in s
    assert "sin alfa" not in s.lower() and "no hay alfa" not in s.lower()
    e["ml_null_and_mdic"]["models"]["ridge_interactions_huber"]["mdic_80pct_power_alpha05"] = .1234
    assert "~0.123" in render(audit,e)

def test_locked_protocol_and_rejected_shadow(tmp_path, capsys):
    from hashlib import sha256
    from reto_quant_v2.friction_evidence import V1_1_SHA256
    receipt = json.loads((ROOT/"artifacts/preregistro-friccion-v1_1.sha256.json").read_bytes())
    assert sha256((ROOT/receipt["path"]).read_bytes()).hexdigest() == receipt["sha256"] == V1_1_SHA256
    source = tmp_path / "real.json"
    source.write_text('{"data_kind":"LICENSED_RESEARCH"}')
    assert main(["shadow-run","--input",str(source),"--out",str(tmp_path/"orders")]) == 2
    assert "REAL_SHADOW_PROVIDER_PENDING_PHASE_2" in capsys.readouterr().err
    assert not (tmp_path/"orders").exists()


def test_all_audit_subcommands_discoverable():
    from reto_quant_v2.cli import parser
    commands = parser()
    for name in ("provider-depth","friction-evidence","block-e-null-ppc","friction-report"):
        with pytest.raises(SystemExit) as exc:
            commands.parse_args([name,"--help"])
        assert exc.value.code == 0

def test_future_proxy_family_counts_missing_variants_and_never_adopts(tmp_path):
    # No paid data. An OOS quote without an eligible bar cannot supply an OHLC p-value.
    from reto_quant_v2.friction_evidence import evaluate_ohlc_proxies
    quotes = pd.DataFrame([{"date":"2030-02-01","available_at":"2030-02-01T22:00:00Z",
                            "session_window":"close","row_order":0,"ticker":"AC","market_bucket":"Local",
                            "currency":"MXN","bid":10,"ask":11,"bid_qty":1,"ask_qty":1,"spread_bps":952.38,
                            "valid_two_sided":True}])
    bars = pd.DataFrame([{"date":"2030-02-01","available_at":"2030-02-02T22:00:00Z","ticker":"AC",
                          "market_bucket":"Local","currency":"MXN","high":12,"low":9,"close":10,"volume":2}])
    report = evaluate_ohlc_proxies(quotes,bars,version="v1_1")
    assert report["holm_family_size"] == 24
    assert all(not segment for segment in report["variants"].values())
