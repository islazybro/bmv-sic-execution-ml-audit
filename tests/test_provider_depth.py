"""Checks for the preregistered depth audit with explicitly synthetic file inputs."""
import csv
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOOL = Path(__file__).resolve().parents[1]/"tools"/"provider_depth.py"
spec = importlib.util.spec_from_file_location("provider_depth_script",TOOL)
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)


def _sessions():
    d = date(2018,1,1)
    end = date.fromisoformat(depth.END)
    dates = []
    while d<=end:
        if d.weekday()<5:
            dates.append(d.isoformat())
        d += timedelta(days=1)
    return dates


def _csv(path, columns, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def fixture_inputs():
    days = _sessions()
    end = "2022-06-01"
    listed = [d for d in days if d<=end]
    split, div = listed[400], listed[456]
    raw, ref = [], {}
    for i,d in enumerate(listed):
        mb = 20 if d<split else 10
        adjusted = 9.5 if d<div else 10.
        # Terminal and every other bar have neutral ranges. This stresses the
        # execution fallback without concealing a price quoted on valid_through.
        usable = (i%2==0) and d!=end
        raw.append({"date":d,"open":mb,"high":mb+.01 if usable else mb,
                    "low":mb-.01 if usable else mb,"close":mb,
                    "adjusted_close":adjusted,"volume":1000 if usable else 0})
        ref.setdefault(depth._quarter(d),(d,mb))
    listing = {"market":"BMV","valid_from":"2013-01-02","valid_through":end,
               "identity_evidence":"fixture-source","event_type":"DELISTING"}
    return days, listing, raw, [{"date":split,"split":"2.0/1.0"}], [
        {"date":div,"currency":"MXN","unadjustedValue":.5}], dict(ref.values()), {split:"2"}


def test_depth_adjustments_in_binary64_and_sparse_spread_fallback():
    days,listing,*inputs = fixture_inputs()
    out = depth.audit_symbol("TERRA13",listing,days,*inputs)
    assert out["status"]=="PASS"
    assert out["coverage"]==1 and out["observed_last"]==out["valid_through"]
    assert out["reproduced_adjusted_rows"]==out["observed_sessions"]
    assert out["split_checks"][0]["code"]=="MATCH" and out["native_cash_events"]==1
    assert out["ohlcv"]["spread_proxy_status"]=="FALLBACK_REQUIRED"
    assert out["ohlcv"]["adjacent_usable_pairs"]==0


@pytest.mark.parametrize("change,code", [
    ("missing_last","LISTING_BOUNDARY_CLOSE_MISSING"),
    ("truncated","DEPTH_OR_COVERAGE_INSUFFICIENT"),
    ("rescale","RAW_CLOSE_REFERENCE_MISMATCH"),
    ("subcent","RAW_CLOSE_PRECISION_ANOMALY"),
    ("wrong_split","INDEPENDENT_SPLITS_MISMATCH"),
    ("adjusted_only","ADJUSTED_SERIES_DOES_NOT_REPRODUCE"),
])
def test_depth_does_not_accept_truncation_or_rebasing(change,code):
    days, listing, raw, splits, dividends, refs, receipts = fixture_inputs()
    if change=="missing_last":
        raw.pop()
    elif change=="truncated":
        raw = raw[-150:]
        splits,dividends,receipts = [],[],{}
    elif change=="rescale":
        for key in ("open","high","low","close"):
            raw[0][key] *= .8
    elif change=="subcent":
        raw[-2].update(close=10.0001,high=10.01)
    elif change=="wrong_split":
        splits[0]["split"] = "3/1"
    else:
        raw[0]["adjusted_close"] = 15.
    out = depth.audit_symbol("TERRA13",listing,days,raw,splits,dividends,refs,receipts)
    assert out["status"]=="FAIL" and code in out["failures"]


def test_cli_has_hard_missing_pass_and_tamper_states(tmp_path):
    out = tmp_path/"result.json"
    terms = tmp_path/"terms.html"
    terms.write_text("Synthetic input",encoding="utf-8")
    catalog = tmp_path/"catalog.json"
    catalog_rows = [{"Code":code,"Exchange":"MX","Currency":"MXN","Isin":isin}
                    for code,isin in depth.COHORT_ISINS.items()]
    catalog_rows += [{"Code":"IBA","Exchange":"MX","Currency":"MXN","Isin":None},
                     {"Code":"OTHER","Exchange":"MX","Currency":"MXN","Isin":"US1234567890"}]
    catalog.write_text(json.dumps(catalog_rows),encoding="utf-8")
    root = tmp_path/"payload"
    root.mkdir()
    digest = sha256(terms.read_bytes()).hexdigest()
    cmd = [sys.executable,"-B",str(TOOL),"--input-dir",str(root),"--catalog",str(catalog),
           "--terms",str(terms),"--terms-sha256",digest,"--out",str(out)]
    days, listing, raw, splits, divs, ref, ref_splits = fixture_inputs()
    _csv(root/"sessions_bmv.csv",("date",),[(d,) for d in days])
    run = subprocess.run(cmd,check=False,capture_output=True,text=True)
    assert run.returncode==2, run.stderr
    receipt = out.read_bytes()
    blocked = json.loads(receipt)
    assert blocked["protocol"]=="EODHD_DEPTH_2018_2026_V1_1"
    assert blocked["status"]=="BLOCKED_MISSING_INPUTS"
    assert len(blocked["missing"])==28 and "sessions_bmv.csv" not in blocked["missing"]
    assert blocked["calendar"]["sha256"]==sha256((root/"sessions_bmv.csv").read_bytes()).hexdigest()
    assert blocked["calendar"]["sessions"]==len(days)
    assert tuple(blocked["catalog_verified"])==depth.COHORT
    assert blocked["catalog_verified_isins"]["GMXT"]=="MX01GM1Z0019"
    hygiene = blocked["catalog_hygiene"]
    assert (hygiene["total_entries"],hygiene["mx_isin_entries"],hygiene["null_isin_entries"],
            hygiene["other_non_null_isin_entries"])==(10,8,1,1)
    assert hygiene["examples_outside_bmv_cohort"][0]["code"]=="IBA"
    repeated = subprocess.run(cmd,check=False,capture_output=True,text=True)
    assert repeated.returncode!=0 and out.read_bytes()==receipt
    _csv(root/"listings.csv",depth.LISTING_COLUMNS,[(code,*listing.values()) for code in depth.COHORT])
    _csv(root/"reference_closes.csv",("code","date","close_mxn"),
         [(code,d,v) for code in depth.COHORT for d,v in ref.items()])
    _csv(root/"reference_splits.csv",("code","date","ratio"),
         [(code,d,v) for code in depth.COHORT for d,v in ref_splits.items()])
    for code in depth.COHORT:
        for kind,data in zip(depth.TYPES,(raw,splits,divs),strict=True):
            (root/f"{code}.MX.{kind}.json").write_text(json.dumps(data),encoding="utf-8")
    evidence = {field:"fixture independent record" for field in ("calendar_source","listing_source",
                "reference_closes_source","reference_splits_source")}
    evidence["sha256"] = {p.name:sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    (root/"evidence.json").write_text(json.dumps(evidence),encoding="utf-8")
    assert depth.audit(root,catalog,terms,digest)["status"]=="PASS"
    with (root/"TERRA13.MX.eod.json").open("a") as f:
        f.write("\n")
    invalid = depth.audit(root,catalog,terms,digest)
    assert invalid["status"]=="FAIL" and invalid["detail"]=="EVIDENCE_SHA256_MISMATCH"


def _tail(day, value=10, volume=0, opening=None):
    return {"date":day,"open":value if opening is None else opening,
            "high":value,"low":value,"close":value,"adjusted_close":value,"volume":volume}


@pytest.mark.parametrize("code,event,count", [("ALFAA","TICKER_RENAME",8),("TERRA13","DELISTING",10)])
def test_only_bounded_phantom_bars_are_trimmed_without_changing_in_scope_statistics(code,event,count):
    days,listing,raw,splits,divs,refs,receipts = fixture_inputs()
    listing["event_type"] = event
    if event=="TICKER_RENAME":
        listing["successor_code"] = "SIGMAFA"
    first = days.index(listing["valid_through"])+1
    tail_days = days[first:first+count]
    cropped = depth.audit_symbol(code,listing,days,raw,splits,divs,refs,receipts)
    audit = depth.audit_symbol(code,listing,days,raw+[_tail(day) for day in tail_days],splits,divs,refs,receipts)
    assert cropped["status"]==audit["status"]=="PASS"
    assert audit["event_type"]==event
    assert audit["successor_code"]==listing.get("successor_code")
    assert [r["date"] for r in audit["phantom_trailing_bars"]]==tail_days
    assert [r["session_offset"] for r in audit["phantom_trailing_bars"]]==list(range(1,count+1))
    assert audit["outside_expected"]==[]
    for field in ("coverage","observed_last","observed_sessions","reproduced_adjusted_rows","adjustment_errors"):
        assert audit[field]==cropped[field]
    assert audit["ohlcv"]==cropped["ohlcv"]|{"rows_received":len(raw)+count}


@pytest.mark.parametrize("variant", ("positive_volume","different_close","different_open","eleventh_session",
                                     "weekend","missing_terminal"))
def test_disallowed_post_event_bars_keep_hard_failure(variant):
    days,listing,raw,splits,divs,refs,receipts = fixture_inputs()
    first = days.index(listing["valid_through"])+1
    day = days[first]
    if variant=="eleventh_session":
        day = days[first+10]
    elif variant=="weekend":
        day = "2022-06-04"
    if variant=="missing_terminal":
        raw.pop()
    row = _tail(day,value=10.01 if variant=="different_close" else 10,
                volume=1 if variant=="positive_volume" else 0,
                opening=9.99 if variant=="different_open" else None)
    audit = depth.audit_symbol("TERRA13",listing,days,raw+[row],splits,divs,refs,receipts)
    assert audit["status"]=="FAIL"
    assert "BARS_OUTSIDE_EXPECTED_LISTING_SESSIONS" in audit["failures"]
    assert audit["outside_expected"]==[day] and not audit["phantom_trailing_bars"]
    if variant=="missing_terminal":
        assert "LISTING_BOUNDARY_CLOSE_MISSING" in audit["failures"]


def test_event_evidence_must_identify_delisting_or_rename():
    days,listing,*inputs = fixture_inputs()
    listing.pop("event_type")
    with pytest.raises(ValueError,match="UNVERIFIED_LISTING_EVENT_TYPE"):
        depth.audit_symbol("ALFAA",listing,days,*inputs)


def test_catalog_rejects_mislabeled_gmxt_even_with_local_mxn_labels(tmp_path):
    catalog = tmp_path/"catalog.json"
    terms = tmp_path/"terms.html"
    terms.write_text("Synthetic terms",encoding="utf-8")
    rows = [{"Code":code,"Exchange":"MX","Currency":"MXN","Isin":isin}
            for code,isin in depth.COHORT_ISINS.items()]
    next(row for row in rows if row["Code"]=="GMXT")["Isin"] = None
    catalog.write_text(json.dumps(rows),encoding="utf-8")
    report = depth.audit(tmp_path,catalog,terms,sha256(terms.read_bytes()).hexdigest())
    assert report["status"]=="FAIL" and report["failure"]=="CATALOG_OR_TERMS_UNVERIFIED"
    assert "GMXT" not in report["catalog_verified"]


def test_extreme_reverse_split_keeps_the_binary64_reconstruction_and_strict_ratio():
    days,listing,raw,*_ = fixture_inputs()
    split = raw[400]["date"]
    for row in raw:
        value = .02 if row["date"]<split else 100_000
        row.update(open=value,high=value,low=value,close=value,adjusted_close=100_000)
    reference = {}
    for row in raw:
        reference.setdefault(depth._quarter(row["date"]),(row["date"],row["close"]))
    result = depth.audit_symbol("AEROMEX",listing,days,raw,[{"date":split,"split":"1/5000000"}],[],
                                dict(reference.values()),{split:"1/5000000"})
    assert result["status"]=="PASS"
    assert result["reproduced_adjusted_rows"]==len(raw)
    check, = result["split_checks"]
    assert check["code"]=="MATCH"
    assert Decimal(check["reproduced_ratio"])==Decimal("2e-7")
    assert Decimal(check["strict_relative_tolerance"])==Decimal("1e-8")
