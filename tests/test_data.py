from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from reto_quant_v2.data import (CorporateAction, blocked_events, fx_quote, ingest, permission, return_panel,
                                sha, split_adjustment, validate_prices)

CUT="2026-11-13T15:00:00-06:00"
DAY="2026-11-13"


def bar(ticker="AAA",date=DAY):
    return dict(date=date,ticker=ticker,market_bucket="Local",currency="MXN",open=100.,high=103.,low=98.,
                close=101.,volume=1000,bid=100.9,ask=101.1,bid_qty=20,ask_qty=10,
                quote_timestamp=date+"T14:55:00-06:00",available_at=date+"T14:58:00-06:00")


def test_no_future_price_or_publication():
    for future in (bar(date="2026-11-14"),bar()|{"available_at":"2026-11-13T15:01:00-06:00"},
                   bar()|{"quote_timestamp":"2026-11-13T15:01:00-06:00"}):
        with pytest.raises(ValueError,match="FUTURE_OBSERVATION"):
            validate_prices(pd.DataFrame([future]),DAY,CUT)
    with pytest.raises(ValueError,match="TIMEZONE"):
        validate_prices(pd.DataFrame([bar()]),DAY,"2026-11-13T15:00:00")


def test_ohlc_and_quotes_fail_separately():
    bars=[bar("A")|{"low":150},bar("B")|{"bid":102},bar("C")|{"ask_qty":0},
          bar("D")|{"quote_timestamp":DAY+"T13:55:00-06:00"},bar("E"),bar("F")|{"open":None}]
    out=validate_prices(pd.DataFrame(bars),DAY,CUT)
    assert out.price_state.tolist()==["INVALID_PRICE","ADMITTED","ADMITTED","ADMITTED","ADMITTED","INVALID_PRICE"]
    assert out.fill_state.tolist()==["MISSING_SIDE_NO_FILL"]*4+["ADMITTED","MISSING_SIDE_NO_FILL"]


def test_sparse_preserves_missing_consecutive_support():
    history=pd.DataFrame([bar("A","2026-11-10"),bar("A","2026-11-13"),bar("B","2026-11-10"),
                          bar("B","2026-11-11"),bar("B","2026-11-13")])
    valid=validate_prices(history,DAY,CUT)
    dates=["2026-11-10","2026-11-11","2026-11-13"]
    with pytest.raises(ValueError,match="INSUFFICIENT_CONTIGUOUS_SUPPORT"):
        return_panel(valid,dates,["A","B"])
    out,n=return_panel(valid,dates,["A","B"],"sparse")
    assert n.tolist()==[1,1]
    assert np.isnan(out.A).all()


def test_event_knowledge_cutoff_and_split():
    events=[CorporateAction("DIV","EX_DIVIDEND","2026-11-17","2026-11-12T09:00:00-06:00"),
            CorporateAction("LATE","EARNINGS","2026-11-17","2026-11-14T09:00:00-06:00"),
            CorporateAction("OPA","CASH_TENDER","2026-11-20","2026-11-13T12:00:00-06:00"),
            CorporateAction("S","SPLIT","2026-11-13","2026-11-13T14:00:00-06:00",2),
            CorporateAction("S","SPLIT","2026-11-15","2026-11-13T14:00:00-06:00",7)]
    assert blocked_events(events,DAY,"2026-12-02",CUT)=={"DIV","OPA"}
    assert blocked_events(events,DAY,"2026-12-02",CUT,True)=={"OPA"}
    assert split_adjustment(events,"S",DAY,CUT,["2026-11-10",DAY]).tolist()==[.5,1]


def test_fx_requires_dated_published_quote():
    rates=pd.DataFrame([{"date":DAY,"available_at":DAY+"T14:00:00-06:00","usd_mxn":18.5},
                        {"date":DAY,"available_at":DAY+"T16:00:00-06:00","usd_mxn":90}])
    assert fx_quote(rates,DAY,CUT,"USD")==18.5
    assert fx_quote(rates,DAY,CUT,"MXN")==1.
    with pytest.raises(ValueError,match="FX_MISSING"):
        fx_quote(rates,"2026-11-12",CUT,"USD")


def test_license_contamination_hash_and_n(tmp_path):
    p=tmp_path/"panel.csv"
    m=tmp_path/"source.json"
    pd.DataFrame([bar(f"T{k:02d}") for k in range(30)]+[bar("T00","2026-10-30")]).to_csv(p,index=False)
    meta=dict(source="Public sample",license_status="VERIFIED",license_evidence="fixture",holdout_status="CLEAN",fit_policy="ALLOW",sha256=sha(p))
    m.write_text(json.dumps(meta),encoding="utf-8")
    report=ingest(p,m,DAY,CUT)
    assert report["distinct_admitted"]==30 and not report["fit_allowed_on_full_input"]
    assert report["statuses"]==["CONTAMINATED_JAN_OCT_2026"]
    assert permission(meta|{"source":"Si Bolsa"})=="LICENSE_NOT_VERIFIED"
    assert permission(meta|{"license_status":"NOT_VERIFIED"})=="LICENSE_NOT_VERIFIED"
    m.write_text(json.dumps(meta|{"sha256":"other"}),encoding="utf-8")
    with pytest.raises(ValueError,match="SOURCE_HASH_MISMATCH"):
        ingest(p,m,DAY,CUT)


def test_parquet_ingest(tmp_path):
    pytest.importorskip("pyarrow")
    p=tmp_path/"panel.parquet"
    m=tmp_path/"source.json"
    pd.DataFrame([bar(f"T{k:02d}") for k in range(30)]).to_parquet(p)
    m.write_text(json.dumps(dict(source="Public sample",license_status="VERIFIED",license_evidence="fixture",
        holdout_status="CLEAN",fit_policy="ALLOW",sha256=sha(p))),encoding="utf-8")
    result=ingest(p,m,DAY,CUT)
    assert result["fit_allowed_on_full_input"] and result["mode"]=="VALIDATION_ONLY"
