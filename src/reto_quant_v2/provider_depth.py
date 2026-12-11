"""Preregistered EODHD 2018–2026 depth audit. All inputs are local."""
import csv
from datetime import date
from decimal import Decimal
from math import isfinite
from pathlib import Path
import json

from .bar_history import listing_bar_state
from .data import sha
from reto_quant_v2.provider_acceptance import split_price_comparison

START, END = "2018-01-01", "2026-11-13"
PROTOCOL = "EODHD_DEPTH_2018_2026_V1_1"
COHORT_ISINS = {
    "TERRA13":"MXCFTE0B0005",
    "ALFAA":"MXP000511016",
    "AEROMEX":"MX01AE010005",
    "BACHOCOB":"MX01BA1D0003",
    "BSMXB":"MX41BS060005",
    "GMXT":"MX01GM1Z0019",
    "IENOVA":"MX01IE060002",
    "LALAB":"MX01LA040003",
}
COHORT = tuple(COHORT_ISINS)
EVENT_TYPES = {"DELISTING","TICKER_RENAME"}
MAX_TRAILING_SESSIONS = 10
LISTING_COLUMNS = ("code","market","valid_from","valid_through","identity_evidence","event_type")
MIN_SESSIONS, MIN_COVERAGE, MAX_GAP = 500, Decimal(".95"), 10
ADJ_TICK, BASE_TOL = Decimal(".0001"), Decimal("1e-8")
MIN_PROXY_SHARE, MIN_PROXY_PAIRS = .60, 30
TABLES = ("listings.csv","sessions_bmv.csv","reference_closes.csv","reference_splits.csv")
TYPES = ("eod","splits","dividends")


def _iso(text):
    if date.fromisoformat(text).isoformat()!=text:
        raise ValueError("INVALID_ISO_SESSION:" + text)
    return text


def _json(path):
    return json.loads(path.read_bytes(),parse_float=Decimal)


def _csv(path, columns):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        if not set(columns)<=set(reader.fieldnames or ()):
            raise ValueError("MISSING_COLUMNS:" + path.name)
        return list(reader)


def _unique(rows, key):
    result = {}
    for row in rows:
        k = row[key]
        if k in result:
            raise ValueError("DUPLICATE_KEY:" + str(k))
        result[k] = row
    return result


def _positive(value):
    number = Decimal(str(value))
    if not number.is_finite() or number<=0:
        raise ValueError("INVALID_NONPOSITIVE_NUMBER")
    return number


def _ratio(value):
    num, sep, den = str(value).partition("/")
    return _positive(num)/_positive(den) if sep else _positive(num)


def _quarter(day):
    return day[:4] + "Q" + str((int(day[5:7])-1)//3+1)


def rebuild_adjusted(closes, sessions, splits, dividends):
    """Binary64 backward adjustment anchored to final raw close.

    Cash uses native unadjusted per-share MXN paid per pre-event share on
    dividend-only dates. Corporate actions require the prior market session.
    """
    prev = dict(zip(sessions[1:],sessions))
    marks = {}
    factor = 1.0
    for day in reversed(sessions):
        if day in closes:
            marks[day] = float(closes[day])*factor
        if day not in splits and day not in dividends:
            continue
        if day in splits and day in dividends:
            raise ValueError("SAME_DAY_SPLIT_DIVIDEND_AMBIGUITY:" + day)
        if day not in closes or prev.get(day) not in closes:
            raise ValueError("MISSING_ACTION_BOUNDARY_CLOSE:" + day)
        if day in splits:
            factor /= float(splits[day])
        else:
            cash = float(dividends[day])
            previous = float(closes[prev[day]])
            if not 0<cash<previous:
                raise ValueError("NON_MULTIPLICATIVE_DISTRIBUTION:" + day)
            factor *= 1-cash/previous
        if not isfinite(factor) or factor<=0:
            raise ValueError("INVALID_ADJUSTMENT_FACTOR")
    return marks


def audit_symbol(code, listing, sessions, bars, splits, dividends, reference, reference_splits):
    if listing["market"]!="BMV" or not listing["identity_evidence"].strip():
        raise ValueError("IDENTITY_OR_MARKET_NOT_ATTESTED")
    event_type = listing.get("event_type")
    if event_type not in EVENT_TYPES:
        raise ValueError("UNVERIFIED_LISTING_EVENT_TYPE")
    successor = (listing.get("successor_code") or "").strip() or None
    if successor is not None and (event_type!="TICKER_RENAME" or successor==code):
        raise ValueError("INVALID_LISTING_EVENT_SUCCESSOR")
    start, end = _iso(listing["valid_from"]), _iso(listing["valid_through"])
    if start>end or not START<=end<=END or end not in sessions:
        raise ValueError("UNVERIFIED_VALID_THROUGH_SESSION")
    expected = [day for day in sessions if max(START,start)<=day<=end]
    if not expected:
        raise ValueError("EMPTY_EXPECTED_HISTORY")
    observed = _unique(bars,"date")
    prices, adjusted = {}, {}
    precision, out_of_scope, phantom = [], [], []
    h_gt_l = positive_volume = usable = 0
    good = set()
    scope = set(expected)
    terminal_close = _positive(observed[end]["close"]) if end in observed else None
    next_session = sessions.index(end)+1
    tail_offsets = {day:i for i,day in enumerate(sessions[next_session:next_session+MAX_TRAILING_SESSIONS],1)}
    for day,row in sorted(observed.items()):
        _iso(day)
        if day not in scope:
            if day in tail_offsets and listing_bar_state(row,end,terminal_close) == "PHANTOM":
                phantom.append({"date":day,"session_offset":tail_offsets[day],"close":str(terminal_close),"volume":0})
            else:
                out_of_scope.append(day)
            continue
        op,high,low,close,adjusted_close = tuple(_positive(row[col]) for col in (
            "open","high","low","close","adjusted_close"))
        volume = Decimal(str(row["volume"]))
        if not (low<=min(op,close) and max(op,close)<=high and volume.is_finite() and volume>=0):
            raise ValueError("MALFORMED_OHLCV:" + day)
        prices[day] = close
        adjusted[day] = adjusted_close
        if close.normalize().as_tuple().exponent < -2:
            precision.append({"date":day,"close":str(close)})
        h_gt_l += int(high>low)
        positive_volume += int(volume>0)
        if high>low and volume>0:
            usable += 1
            good.add(day)

    failures = []
    ratio_coverage = Decimal(len(prices))/len(expected)
    gap, largest_gap = 0,0
    for day in expected:
        gap = 0 if day in prices else gap+1
        largest_gap = max(largest_gap,gap)
    if len(expected)<MIN_SESSIONS or ratio_coverage<MIN_COVERAGE or largest_gap>MAX_GAP:
        failures.append("DEPTH_OR_COVERAGE_INSUFFICIENT")
    if expected[0] not in prices or end not in prices:
        failures.append("LISTING_BOUNDARY_CLOSE_MISSING")
    if out_of_scope:
        failures.append("BARS_OUTSIDE_EXPECTED_LISTING_SESSIONS")
    if precision:
        failures.append("RAW_CLOSE_PRECISION_ANOMALY")

    vendor_splits = {_iso(day):_ratio(row["split"]) for day,row in _unique(splits,"date").items()
                     if expected[0]<=day<=end}
    expected_splits = {_iso(day):_ratio(value) for day,value in reference_splits.items() if expected[0]<=day<=end}
    split_dates = sorted(set(vendor_splits)|set(expected_splits))
    reconciliation = [
        {"date":day,"vendor_ratio":str(vendor_splits[day]) if day in vendor_splits else None,
         "reference_ratio":str(expected_splits[day]) if day in expected_splits else None,
         "match":vendor_splits.get(day)==expected_splits.get(day)}
        for day in split_dates]
    if not all(row["match"] for row in reconciliation) or any(value==1 for value in vendor_splits.values()):
        failures.append("INDEPENDENT_SPLITS_MISMATCH")
    cash = {}
    for day,row in _unique(dividends,"date").items():
        _iso(day)
        if not expected[0]<=day<=end:
            continue
        if row.get("currency")!="MXN" or row.get("unadjustedValue") is None:
            raise ValueError("NON_NATIVE_CASH_DIVIDEND:" + day)
        cash[day] = _positive(row["unadjustedValue"])
    if (set(vendor_splits)|set(cash))-scope:
        failures.append("ACTION_OUTSIDE_EXPECTED_SESSION")
    rebuilt = rebuild_adjusted(prices,expected,vendor_splits,cash)
    adjustment_errors = []
    for day in sorted(rebuilt):
        actual = float(adjusted[day])
        error = abs(rebuilt[day]-actual)
        if error>float(ADJ_TICK)/2 + abs(rebuilt[day])*float(BASE_TOL):
            adjustment_errors.append({"date":day,"provider":actual,"reconstructed":rebuilt[day],"absolute_error":error})
    if adjustment_errors:
        failures.append("ADJUSTED_SERIES_DOES_NOT_REPRODUCE")
    previous = dict(zip(expected[1:],expected))
    split_checks = []
    for day,ratio in sorted(vendor_splits.items()):
        prior = previous.get(day)
        if prior in prices and day in prices:
            split_checks.append({"date":day,"previous_session":prior} | split_price_comparison(
                prices[prior],prices[day],adjusted[prior],adjusted[day],ratio,BASE_TOL,ADJ_TICK))
    if len(split_checks)!=len(vendor_splits) or not all(row["passed"] for row in split_checks):
        failures.append("SPLIT_NOT_REPRODUCED")

    common = sorted(set(prices) & set(reference))
    quarters_missing = sorted({_quarter(day) for day in expected} - {_quarter(day) for day in common})
    divergent = []
    for day in common:
        independent = _positive(reference[day])
        if abs(prices[day]-independent)>max(Decimal(".02"),independent*Decimal(".001")):
            divergent.append({"date":day,"provider":str(prices[day]),"independent":str(independent)})
    if quarters_missing:
        failures.append("RAW_CLOSE_REFERENCE_COVERAGE_INSUFFICIENT")
    if divergent:
        failures.append("RAW_CLOSE_REFERENCE_MISMATCH")
    pairs = sum(a in good and b in good for a,b in zip(expected,expected[1:]))
    n = len(prices)
    usable_fraction = usable/n if n else None
    proxy = "ESTIMABLE" if n and pairs>=MIN_PROXY_PAIRS and usable_fraction>=MIN_PROXY_SHARE else "FALLBACK_REQUIRED"
    return {"code":code,"status":"FAIL" if failures else "PASS","failures":sorted(set(failures)),
            "event_type":event_type,"successor_code":successor,"phantom_trailing_bars":phantom,
            "expected_first":expected[0],"valid_through":end,"observed_first":min(prices,default=None),
            "observed_last":max(prices,default=None),"expected_sessions":len(expected),"observed_sessions":n,
            "coverage":float(ratio_coverage),"longest_gap":largest_gap,"missing":sorted(scope-set(prices)),
            "outside_expected":out_of_scope,"close_precision_anomalies":precision,"matched_reference_closes":len(common),
            "missing_reference_quarters":quarters_missing,"divergent_reference_closes":divergent,
            "independent_splits":reconciliation,"split_checks":split_checks,
            "split_evidence":"VERIFIED_EVENTS" if split_dates else "INDEPENDENT_EMPTY_ACTION_INVENTORY",
            "native_cash_events":len(cash),"reproduced_adjusted_rows":len(rebuilt)-len(adjustment_errors),
            "adjustment_errors":adjustment_errors,"ohlcv":{"rows_received":len(observed),"rows_in_scope":n,
                "h_gt_l":h_gt_l,"h_gt_l_fraction":h_gt_l/n if n else None,
                "zero_volume":n-positive_volume,"usable_fraction":usable_fraction,"adjacent_usable_pairs":pairs,
                "spread_proxy_status":proxy}}


def _catalog_hygiene(rows):
    mx_rows = [row for row in rows if isinstance(row.get("Isin"),str) and row["Isin"].startswith("MX")]
    null_count = sum("Isin" in row and row["Isin"] is None for row in rows)
    missing_count = sum("Isin" not in row for row in rows)
    examples = ("IBA","FMX","ASR","PAC","TV","WMMVF","GRBMF","KCDMF","ALFFF")
    return {"total_entries":len(rows),"mx_isin_entries":len(mx_rows),"null_isin_entries":null_count,
            "missing_isin_key_entries":missing_count,
            "other_non_null_isin_entries":len(rows)-len(mx_rows)-null_count-missing_count,
            "master_filter":"MEXICAN_ISIN_AND_INDEPENDENTLY_VERIFIED_BMV_MXN",
            "excluded_code":"IBA",
            "examples_outside_bmv_cohort":[
                {"code":row["Code"],"name":row.get("Name"),"isin":row.get("Isin"),
                 "catalog_exchange":row.get("Exchange"),"catalog_currency":row.get("Currency")}
                for row in rows if row.get("Code") in examples and row.get("Isin") is None]}


def _bmv_sessions(path):
    sessions = [_iso(row["date"]) for row in _csv(path,("date",))]
    if (sessions!=sorted(set(sessions)) or not sessions or sessions[0][:4]!="2018"
            or sessions[-1]!=END or any(not START<=day<=END for day in sessions)):
        raise ValueError("INVALID_INDEPENDENT_BMV_CALENDAR")
    return sessions


def audit(input_dir, catalog, terms, expected_terms):
    root = Path(input_dir)
    files = (*TABLES, *(f"{name}.MX.{kind}.json" for name in COHORT for kind in TYPES))
    missing = [name for name in (*files,"evidence.json") if not (root/name).is_file()]
    report = {"protocol":PROTOCOL,"start":START,"end":END,"cohort":list(COHORT),
              "max_phantom_trailing_sessions":MAX_TRAILING_SESSIONS,
              "status":"BLOCKED_MISSING_INPUTS","missing":missing,"results":[],"authorized_to_fit":False}
    try:
        report["catalog_sha256"] = sha(catalog)
        catalog_rows = _json(catalog)
        if not isinstance(catalog_rows,list):
            raise ValueError("INVALID_DELISTED_CATALOG")
        report["catalog_hygiene"] = _catalog_hygiene(catalog_rows)
        catalog_map = _unique([row for row in catalog_rows if row["Code"] in COHORT],"Code")
        report["catalog_verified_isins"] = {
            code:isin for code,isin in COHORT_ISINS.items() if code in catalog_map
            and catalog_map[code].get("Exchange")=="MX" and catalog_map[code].get("Currency")=="MXN"
            and catalog_map[code].get("Isin")==isin
        }
        report["catalog_verified"] = list(report["catalog_verified_isins"])
        report["terms_sha256"] = sha(terms)
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
        return report | {"status":"FAIL","failure":"CATALOG_OR_TERMS_UNVERIFIED","detail":str(error)}
    if report["catalog_verified"]!=list(COHORT) or report["terms_sha256"]!=expected_terms.lower() or not Path(terms).stat().st_size:
        return report | {"status":"FAIL","failure":"CATALOG_OR_TERMS_UNVERIFIED"}
    try:
        if "sessions_bmv.csv" not in missing:
            calendar = root/"sessions_bmv.csv"
            sessions = _bmv_sessions(calendar)
            report["calendar"] = {"status":"PRESENT_VALID_FORMAT","sha256":sha(calendar),
                                  "sessions":len(sessions),"first":sessions[0],"last":sessions[-1]}
        if missing:
            return report
        evidence = _json(root/"evidence.json")
        report["evidence_sha256"] = sha(root/"evidence.json")
        for field in ("calendar_source","listing_source","reference_closes_source","reference_splits_source"):
            label = evidence[field]
            if not isinstance(label,str) or not label.strip() or "eodhd" in label.lower():
                raise ValueError("INDEPENDENT_EVIDENCE_REQUIRED:" + field)
        digests = {name:sha(root/name) for name in files}
        if digests != evidence["sha256"]:
            raise ValueError("EVIDENCE_SHA256_MISMATCH")
        report["input_sha256"] = digests
        report["evidence_sources"] = {key:value for key,value in evidence.items() if key!="sha256"}
        listings = _unique(_csv(root/"listings.csv",LISTING_COLUMNS),"code")
        if set(listings)!=set(COHORT):
            raise ValueError("INCOMPLETE_INDEPENDENT_LISTING_COHORT")
        references, corporate = ({code:{} for code in COHORT} for _ in range(2))
        for target,name,col in ((references,"reference_closes.csv","close_mxn"),(corporate,"reference_splits.csv","ratio")):
            for row in _csv(root/name,("code","date",col)):
                day = _iso(row["date"])
                if day in target[row["code"]]:
                    raise ValueError("DUPLICATE_REFERENCE_KEY:" + name)
                target[row["code"]][day] = row[col]
        for code in COHORT:
            try:
                bars, splits, divs = (_json(root/f"{code}.MX.{kind}.json") for kind in TYPES)
                result = audit_symbol(code,listings[code],sessions,bars,splits,divs,references[code],corporate[code])
            except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
                result = {"code":code,"status":"FAIL","failures":["INVALID_SYMBOL_EVIDENCE"],"detail":str(error)}
            report["results"].append(result)
        return report | {"status":"PASS" if all(row["status"]=="PASS" for row in report["results"]) else "FAIL"}
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
        return report | {"status":"FAIL","failure":"UNVERIFIED_INPUTS","detail":str(error)}


def add_arguments(parser):
    for name in ("input-dir","catalog","terms","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--terms-sha256",required=True)


def execute(args):
    report = audit(args.input_dir,args.catalog,args.terms,args.terms_sha256)
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(report,out,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")
    print(report["status"])
    return {"PASS":0,"FAIL":1,"BLOCKED_MISSING_INPUTS":2}[report["status"]]
