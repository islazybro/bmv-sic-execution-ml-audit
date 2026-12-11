"""Offline audit of provider bars, source-specific references and calendar evidence."""
from decimal import Decimal
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import sha, table, timestamps

from .bar_history import SOURCE_BY_BASIS, price_source

UNTAGGED = "UNATTRIBUTED"


def _required(frame, columns):
    if missing := set(columns) - set(frame):
        raise ValueError("MISSING_COLUMNS:" + ",".join(sorted(missing)))
    return frame


def _days(column):
    days = pd.to_datetime(column, format="%Y-%m-%d")
    names = days.dt.strftime("%Y-%m-%d").fillna("")
    if not names.eq(column.astype("string").fillna("")).all():
        raise ValueError("INVALID_SESSION_DATE")
    return names


def _positive(frame, column):
    frame[column] = pd.to_numeric(frame[column])
    if not (np.isfinite(frame[column]) & frame[column].gt(0)).all():
        raise ValueError("INVALID_POSITIVE_VALUE:" + column)


def _read_marks(path, close):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={"ticker":"string", close:"string"})
    return table(path)


def _marks(frame, close):
    _required(frame, {"date", "ticker", close})
    frame["date"] = _days(frame.date)
    frame["ticker"] = frame.ticker.astype("string").fillna("").str.strip()
    if frame.date.eq("").any() or frame.ticker.eq("").any():
        raise ValueError("INVALID_PRICE_KEYS")
    frame["_original_close"] = frame[close].astype("string")
    _positive(frame, close)
    return frame


def _source(frame):
    if "source" not in frame:
        return pd.Series(UNTAGGED, index=frame.index)
    return frame.source.astype("string").fillna("").str.strip().replace("", UNTAGGED)


def _decimal_places(value):
    return max(0, -Decimal(str(value)).normalize().as_tuple().exponent)


def close_precision_rows(frame, close="close"):
    """Flag economic precision above cents, ignoring trailing zero characters."""
    report = []
    local = frame.market_bucket.eq("Local") & frame.currency.eq("MXN")
    for row in frame.loc[local].to_dict("records"):
        value = row.get("_original_close", row[close])
        digits = _decimal_places(value)
        if digits>2:
            report.append({"date":row["date"],"ticker":row["ticker"],"close":str(value),
                           "decimal_places":digits,"source":row.get("source",UNTAGGED)})
    return sorted(report, key=lambda row:(row["ticker"],row["date"]))


def _reference(frame):
    if {"fecha","emisora","serie","precio"} <= set(frame):
        series = frame.serie.astype("string").fillna("").str.strip()
        date = pd.to_datetime(frame.fecha,format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
        ticker = (frame.emisora.astype("string").fillna("").str.strip()+" "+series).str.strip()
        frame = frame.assign(date=date,ticker=ticker).rename(columns={"precio":"close_mxn"})
    frame = _marks(frame,"close_mxn")
    frame["source"] = _source(frame)
    key = ["date","ticker","source"]
    frame = frame[key+["close_mxn"]].drop_duplicates()
    conflicts = []
    for (day,ticker,source), group in frame.loc[frame.duplicated(key,keep=False)].groupby(key,sort=True):
        conflicts.append({"date":day,"ticker":ticker,"source":source,
                          "closes_mxn":sorted(float(value) for value in group.close_mxn)})
    return frame.loc[~frame.duplicated(key,keep=False)], conflicts


def _calendar(frame, dates, rates, has_usd):
    if frame is None:
        common = frozenset(dates)
        return {"basis":"UNION_PROVIDER_REFERENCE_DATES","primary":{"BMV":common,"NYSE":common},
                "eligible":{"BMV":common,"NYSE":common},"fix_basis":None,"market_verified":False}
    day = _days(_required(frame,{"date"}).date)
    if day.eq("").any():
        raise ValueError("INVALID_TRADING_CALENDAR")
    if "market" not in frame:
        if day.duplicated().any():
            raise ValueError("INVALID_TRADING_CALENDAR")
        common = frozenset(day)
        return {"basis":"EXPLICIT_CALENDAR","primary":{"BMV":common,"NYSE":common},
                "eligible":{"BMV":common,"NYSE":common},"fix_basis":None,"market_verified":False}
    market = frame.market
    if not market.isin(["BMV","NYSE","FIX"]).all() or pd.DataFrame({"date":day,"market":market}).duplicated().any():
        raise ValueError("INVALID_TRADING_CALENDAR")
    bmv, nyse, fix = (frozenset(day.loc[market.eq(code)]) for code in ("BMV","NYSE","FIX"))
    if not bmv or (has_usd and not nyse):
        raise ValueError("MISSING_PRIMARY_MARKET_CALENDAR")
    declared_fix = bool(fix)
    fix = fix or frozenset(rates.date)
    return {"basis":"EXPLICIT_MARKET_CALENDARS","primary":{"BMV":bmv,"NYSE":nyse},
            "eligible":{"BMV":bmv,"NYSE":bmv & nyse & fix},"market_verified":True,
            "fix_basis":"DECLARED_FIX_CALENDAR" if declared_fix else "ARCHIVED_FIX_OBSERVATION_DATES"}


def _listing_basis(raw, universe):
    pairs = raw[["ticker","market_bucket","currency"]].drop_duplicates()
    if pairs.duplicated("ticker").any():
        raise ValueError("MULTIPLE_PROVIDER_BASES_FOR_TICKER")
    known = {row.ticker:(row.market_bucket,row.currency) for row in pairs.itertuples(index=False)}
    if {"market_bucket","currency"} <= set(universe):
        for row in universe.itertuples(index=False):
            basis = row.market_bucket,row.currency
            if basis not in SOURCE_BY_BASIS or (row.ticker in known and known[row.ticker]!=basis):
                raise ValueError("UNIVERSE_PROVIDER_BASIS_MISMATCH")
            known[row.ticker] = basis
    return known


def _primary(basis):
    return "NYSE" if basis==("SIC","USD") else "BMV"


def _coverage(prices, universe, calendar, basis_by_ticker, min_fraction):
    by_ticker = {t:set(group.date) for t,group in prices.groupby("ticker")}
    end = max(calendar["primary"]["BMV"])
    rows = []
    for row in universe.sort_values("ticker").itertuples():
        ticker, since, until = row.ticker, row.valid_from, row.valid_through
        market = _primary(basis_by_ticker.get(ticker))
        eligible = calendar["eligible"][market]
        sessions = {day for day in eligible if day>=since and (not until or day<=until)}
        observed = by_ticker.get(ticker,set())
        matched = sessions & observed
        outside_listing = sorted(day for day in observed if day<since or (until and day>until))
        outside_primary = sorted(observed - calendar["primary"][market])
        inactive = bool(until and until<=end)
        terminal = until in observed if inactive else None
        fraction = len(matched)/len(sessions) if sessions else None
        passed = (not outside_listing and not outside_primary and (not inactive or terminal)
                  and (fraction is None or fraction>=min_fraction))
        rows.append({"ticker":ticker,"cohort":"INACTIVE" if inactive else "ACTIVE","valid_from":since,
                     "valid_through":until or None,"valid_through_observed":terminal,
                     "primary_market":market,"denominator":"NYSE_INTERSECT_BMV_INTERSECT_FIX" if
                     calendar["market_verified"] and market=="NYSE" else ("BMV" if calendar["market_verified"] else calendar["basis"]),
                     "expected":len(sessions),"observed":len(matched),"coverage":fraction,
                     "missing_dates":sorted(sessions-observed),"outside_listing_dates":outside_listing,
                     "outside_primary_calendar_dates":outside_primary,
                     "price_dates_excluded_by_market_intersection":sorted((observed-eligible)-set(outside_primary)),
                     "passed":passed})
    return rows, sorted(set(by_ticker) - set(universe.ticker))


def split_price_comparison(raw_before,raw_effective,adj_before,adj_effective,ratio,tolerance,tick=None):
    """Compare the exact ratio to the envelope from a declared adjusted-close tick."""
    rb,re,ab,ae = map(lambda x:Decimal(str(x)),(raw_before,raw_effective,adj_before,adj_effective))
    reproduced = rb*ae/(ab*re)
    relative_error = abs(reproduced/ratio-1)
    row = {"reproduced_ratio":str(reproduced),"relative_error":str(relative_error),
           "strict_relative_tolerance":str(tolerance),"adjusted_price_tick":None if tick is None else str(tick),
           "ratio_rounding_interval":None}
    if tick is not None and min(ab,ae)>tick/2 and ab % tick==0 and ae % tick==0:
        half = tick/2
        low = rb*(ae-half)/(re*(ab+half))
        high = rb*(ae+half)/(re*(ab-half))
        row["ratio_rounding_interval"] = [str(low),str(high)]
        # Base tolerance applies to the exact expected ratio, independently of quantization.
        if relative_error>tolerance and low<=ratio*(1+tolerance) and high>=ratio*(1-tolerance):
            return row | {"passed":True,"code":"MATCH_WITH_PRICE_QUANTIZATION"}
    strict = relative_error<=tolerance
    return row | {"passed":strict,"code":"MATCH" if strict else "RATIO_MISMATCH"}


def _splits(actions, raw, adjusted, calendar, basis_by_ticker, tolerance, tick):
    _required(actions,{"ticker","kind","effective_date","known_at","confirmed","ratio"})
    actions["effective_date"] = _days(actions.effective_date)
    timings = timestamps(actions.known_at)
    confirmed = actions.confirmed.astype(str).str.lower().map({"true":True,"false":False,"1":True,"0":False})
    if (confirmed.isna().any() or timings.isna().any() or actions.effective_date.eq("").any()
            or actions.ticker.astype("string").fillna("").str.strip().eq("").any()
            or actions.duplicated(["ticker","kind","effective_date"]).any()
            or not actions.kind.isin(["SPLIT","REVERSE_SPLIT","DIVIDEND","EX_DIVIDEND"]).all()):
        raise ValueError("INVALID_CORPORATE_ACTION_LEDGER")
    raw = raw.set_index(["ticker","date"])._original_close
    adj = adjusted.set_index(["ticker","date"])._original_close
    ordered = {market:sorted(dates) for market,dates in calendar["primary"].items()}
    predecessors = {market:dict(zip(days[1:],days[:-1])) for market,days in ordered.items()}
    dividends = set(actions.loc[confirmed & actions.kind.isin(["DIVIDEND","EX_DIVIDEND"]),
                                ["ticker","effective_date"]].itertuples(index=False,name=None))
    rows = []
    for action in actions.loc[confirmed & actions.kind.isin(["SPLIT","REVERSE_SPLIT"])].itertuples():
        ratio = Decimal(str(action.ratio))
        market = _primary(basis_by_ticker.get(action.ticker))
        prior_day = predecessors[market].get(action.effective_date)
        previous = (action.ticker,prior_day)
        effective = (action.ticker,action.effective_date)
        keys = (previous,effective)
        row = {"ticker":action.ticker,"effective_date":action.effective_date,"expected_ratio":str(ratio),
               "primary_market":market,"previous_session":prior_day,"reproduced_ratio":None,"passed":False}
        if effective in dividends:
            row["code"] = "SAME_DAY_DISTRIBUTION_AMBIGUITY"
        elif not ratio.is_finite() or ratio<=0 or (action.kind=="SPLIT" and ratio<=1) or (action.kind=="REVERSE_SPLIT" and ratio>=1):
            row["code"] = "INVALID_SPLIT_RATIO"
        elif not prior_day or any(k not in raw.index or k not in adj.index for k in keys):
            row["code"] = "MISSING_EFFECTIVE_DATE_OR_PREVIOUS_PRICE"
        else:
            row.update(split_price_comparison(raw[previous],raw[effective],adj[previous],adj[effective],
                                              ratio,tolerance,tick))
        rows.append(row)
    return rows


def _rates(rates):
    _required(rates,{"date","usd_mxn","fix_timestamp","available_at"})
    rates["date"] = _days(rates.date)
    _positive(rates,"usd_mxn")
    if rates.duplicated("date").any() or rates.date.eq("").any():
        raise ValueError("AMBIGUOUS_FIX_DATES")
    rates["fix_timestamp"] = timestamps(rates.fix_timestamp)
    rates["available_at"] = timestamps(rates.available_at)
    if (rates[["fix_timestamp","available_at"]].isna().any().any()
            or (rates.fix_timestamp>rates.available_at).any()
            or not rates.fix_timestamp.dt.tz_convert("America/Mexico_City").dt.strftime("%Y-%m-%d").eq(rates.date).all()):
        raise ValueError("INVALID_FIX_CLOCK")
    return rates


def _fx(prices, rates, calendar):
    usd = prices.market_bucket.eq("SIC") & prices.currency.eq("USD")
    applicable = (prices.date.isin(calendar["eligible"]["NYSE"]) if calendar["market_verified"] else
                  pd.Series(True,index=prices.index))
    joined = prices.merge(rates,on="date",how="left",validate="many_to_one")
    subset = joined.loc[usd & applicable]
    close = timestamps(subset.primary_close_timestamp)
    wrong_day = close.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").ne(subset.date)
    valid = ~wrong_day & close.notna() & subset.fix_timestamp.notna() & subset.available_at.notna()
    lag = (close-subset.fix_timestamp).dt.total_seconds()/60
    lag_pub = (close-subset.available_at).dt.total_seconds()/60
    rows = [{"date":r.date,"ticker":r.ticker,"close_minus_fix_minutes":float(lag.loc[i]) if valid.loc[i] else None,
             "close_minus_fix_publication_minutes":float(lag_pub.loc[i]) if valid.loc[i] else None,
             "fix_available_at_primary_close":bool(lag_pub.loc[i]>=0) if valid.loc[i] else None}
            for i,r in subset.iterrows()]
    price_mxn = joined.close.astype(float)
    price_mxn.loc[usd] = np.nan
    usable = valid & lag_pub.ge(0)
    close_values = subset.close.to_numpy(dtype=float,na_value=np.nan)
    fx_values = subset.usd_mxn.where(usable).to_numpy(dtype=float,na_value=np.nan)
    price_mxn.loc[subset.index] = close_values*fx_values
    return price_mxn, rows


def _overlap(raw, reference, conflicts, universe, calendar, basis_by_ticker,
             minimum_overlap, minimum_coverage, minimum_corr, max_mae_mxn):
    rows = []
    raw_start, raw_end = min(raw.date), max(raw.date)
    market_start = min(calendar["primary"]["BMV"])
    market_end = max(calendar["primary"]["BMV"])
    start,end = (market_start,market_end) if calendar["market_verified"] else (raw_start,raw_end)
    all_scoped = reference.loc[reference.ticker.isin(universe.ticker)]
    out_of_scope = reference.loc[~reference.ticker.isin(universe.ticker),"ticker"].nunique()
    active = set(universe.loc[universe.valid_through.eq("") | universe.valid_through.gt(market_end),"ticker"])
    cited = set(all_scoped.ticker) | {row["ticker"] for row in conflicts}
    absent_inactive = sorted(set(raw.ticker) - active - cited)
    for ticker in sorted((set(raw.ticker) & active) | cited):
        if ticker not in basis_by_ticker:
            continue
        basis = basis_by_ticker[ticker]
        target_source = price_source(*basis)
        market_days = calendar["eligible"][_primary(basis)]
        local = all_scoped.loc[all_scoped.ticker.eq(ticker)]
        in_span = local.loc[local.date.between(start,end)]
        supported = in_span.loc[in_span.date.isin(market_days)]
        observed_conflicts = [item for item in conflicts if item["ticker"]==ticker and item["date"] in market_days
                              and start<=item["date"]<=end]
        sources = set(supported.source) | {item["source"] for item in observed_conflicts}
        chosen = target_source if sources - {UNTAGGED} else UNTAGGED
        obstacles = [item for item in observed_conflicts if item["source"]==chosen]
        ref = supported.loc[supported.source.eq(chosen)].set_index("date").close_mxn
        provider = raw.loc[raw.ticker.eq(ticker) & raw.date.isin(market_days)]
        actual = provider.set_index("date").close_mxn
        matched = sorted(set(ref.index) & set(actual.dropna().index))
        y,p = ref.reindex(matched),actual.reindex(matched)
        n = len(matched)
        corr = float(y.corr(p)) if n>=2 and y.nunique()>1 and p.nunique()>1 else None
        mae = float((p-y).abs().mean()) if n else None
        ok = bool(not obstacles and n>=minimum_overlap and n>=minimum_coverage*len(ref)
                  and corr is not None and np.isfinite(corr) and corr>=minimum_corr and mae<=max_mae_mxn)
        rows.append({"ticker":ticker,"target_reference_source":target_source,"chosen_reference_source":chosen,
                     "available_sources":sorted(sources),"reference_sessions":len(ref),"matched":n,
                     "correlation":corr if corr is None or np.isfinite(corr) else None,"mae_mxn":mae,
                     "missing_provider_dates":sorted(set(ref.index)-set(matched)),
                     "provider_only_dates":sorted(set(actual.index)-set(ref.index)),
                     "reference_days_excluded_by_market_calendar":sorted(set(in_span.date)-set(market_days)),
                     "conflicting_keys_on_selected_basis":obstacles,"passed":ok})
    return {"instruments":rows,"conflicting_reference_keys":conflicts,"out_of_scope_ticker_count":int(out_of_scope),
            "inactive_without_reference":absent_inactive,
            "reference_dates_outside_comparison_span":sorted(set(all_scoped.loc[~all_scoped.date.between(start,end),"date"])),
            "shared_dates":sorted(set(raw.date)&set(all_scoped.date)),
            "reference_only_dates":sorted(set(all_scoped.loc[all_scoped.date.between(start,end),"date"])-set(raw.date)),
            "provider_only_dates":sorted(set(raw.date)-set(all_scoped.date))}


def provider_acceptance(paths, terms_sha256, *, minimum_active=30, minimum_coverage=.95,
                        minimum_overlap=20, minimum_corr=.95, max_mae_mxn=2.,
                        split_tolerance=Decimal("1e-8"), adjusted_price_tick=None):
    thresholds = {"minimum_active":minimum_active,"minimum_coverage":minimum_coverage,
                  "minimum_overlap_per_ticker":minimum_overlap,"minimum_correlation":minimum_corr,
                  "max_mae_mxn_per_ticker":max_mae_mxn,"split_relative_tolerance":str(split_tolerance),
                  "adjusted_price_tick":None if adjusted_price_tick is None else str(adjusted_price_tick)}
    doc = {"mode":"VALIDATION_ONLY","status":"FAIL","thresholds":thresholds,
           "sha256":{},"codes":[],"authorized_to_fit":False}
    codes = doc["codes"]
    for name,path in sorted(paths.items()):
        try:
            doc["sha256"][name] = sha(path)
        except OSError:
            codes.append("MISSING_" + name.upper())
    supplied = (terms_sha256 or "").lower()
    licence = ("terms" in doc["sha256"] and bool(re.fullmatch(r"[a-f0-9]{64}", supplied))
               and doc["sha256"]["terms"]==supplied and Path(paths["terms"]).stat().st_size>0)
    doc["terms"] = {"expected_sha256":supplied or None,"hash_verified":licence}
    if not licence:
        codes.append("TERMS_EVIDENCE_NOT_VERIFIED")
    required = {"prices","adjusted","actions","fx","universe","reference"}
    missing = required - set(doc["sha256"])
    if missing or ("calendar" in paths and "calendar" not in doc["sha256"]):
        doc["codes"] = sorted(set(codes) | {"MISSING_"+name.upper() for name in missing})
        return doc
    try:
        tick = None if adjusted_price_tick is None else Decimal(str(adjusted_price_tick))
        if (minimum_active<1 or not 0<minimum_coverage<=1 or minimum_overlap<2
                or not -1<=minimum_corr<=1 or not np.isfinite(max_mae_mxn) or max_mae_mxn<0
                or not split_tolerance.is_finite() or split_tolerance<0
                or (tick is not None and (not tick.is_finite() or not 0<tick<=Decimal(".0001")))):
            raise ValueError("INVALID_ACCEPTANCE_THRESHOLDS")
        raw = _marks(_read_marks(paths["prices"],"close"),"close")
        adjusted = _marks(_read_marks(paths["adjusted"],"adjusted_close"),"adjusted_close")
        if raw.empty:
            raise ValueError("EMPTY_PROVIDER_PRICES")
        _required(raw,{"market_bucket","currency","primary_close_timestamp"})
        for side, frame in (("prices",raw),("adjusted",adjusted)):
            frame["source"] = _source(frame)
            dup = frame.loc[frame.duplicated(["date","ticker"],keep=False)]
            if not dup.empty:
                doc["provider_key_conflicts"] = dup[["date","ticker","source","_original_close"]].rename(
                    columns={"_original_close":"value"}).sort_values(["ticker","date","source","value"]).to_dict("records")
                raise ValueError("AMBIGUOUS_PROVIDER_KEYS:" + side)
        if not set(zip(raw.market_bucket,raw.currency))<=set(SOURCE_BY_BASIS):
            raise ValueError("UNSUPPORTED_PRICE_CURRENCY")
        if set(zip(raw.date,raw.ticker))!=set(zip(adjusted.date,adjusted.ticker)):
            codes.append("RAW_ADJUSTED_CALENDAR_MISMATCH")
        else:
            bound = raw.merge(adjusted,on=["date","ticker"],suffixes=("_raw","_adjusted"))
            both_tagged = bound.source_raw.ne(UNTAGGED) & bound.source_adjusted.ne(UNTAGGED)
            if (both_tagged & bound.source_raw.ne(bound.source_adjusted)).any():
                codes.append("RAW_ADJUSTED_SOURCE_MISMATCH")
        anomalies = close_precision_rows(raw)
        doc["raw_close_precision"] = {"policy":"FLAG_LOCAL_MXN_ABOVE_TWO_DECIMALS","count":len(anomalies),
                                      "tickers":sorted({row["ticker"] for row in anomalies}),"rows":anomalies}
        reference, conflicts = _reference(table(paths["reference"]))
        rates = _rates(table(paths["fx"]))
        legacy_dates = set(raw.date) | set(reference.date)
        legacy_dates.update(row["date"] for row in conflicts)
        has_usd = raw.currency.eq("USD").any()
        calendar = _calendar(table(paths["calendar"]) if "calendar" in paths else None,legacy_dates,rates,has_usd)
        primary = calendar["primary"]["BMV"]
        if not primary:
            raise ValueError("EMPTY_AUDIT_CALENDAR")
        if calendar["market_verified"] and minimum_coverage<.95:
            raise ValueError("MARKET_CALENDAR_COVERAGE_BELOW_95_PERCENT")
        reference_in_span = reference.loc[reference.date.between(min(primary),max(primary))]
        if calendar["basis"]=="EXPLICIT_CALENDAR" and not (set(raw.date) | set(reference_in_span.date))<=primary:
            codes.append("PRICE_OUTSIDE_EXPLICIT_CALENDAR")
        universe = _required(table(paths["universe"]),{"ticker","valid_from","valid_through"})
        universe["valid_from"] = _days(universe.valid_from)
        universe["valid_through"] = _days(universe.valid_through)
        if (universe.ticker.astype("string").fillna("").str.strip().eq("").any() or universe.duplicated("ticker").any()
                or universe.valid_from.eq("").any() or (universe.valid_through.ne("") & (universe.valid_through<universe.valid_from)).any()):
            raise ValueError("INVALID_LISTING_UNIVERSE")
        basis = _listing_basis(raw,universe)
        coverage, unknown = _coverage(raw,universe,calendar,basis,minimum_coverage)
        counts = {s:sum(x["cohort"]==s and x["expected"]>0 and x["passed"] for x in coverage)
                  for s in ("ACTIVE","INACTIVE")}
        doc["coverage"] = {"basis":calendar["basis"],"market_calendar_verified":calendar["market_verified"],
                           "fix_basis":calendar["fix_basis"],"start":min(primary),"end":max(primary),"sessions":len(primary),
                           "sessions_by_market":{k:len(v) for k,v in calendar["eligible"].items()},
                           "nyse_bmv_sessions_without_archived_fix":sorted((primary & calendar["primary"]["NYSE"])-set(rates.date))
                           if calendar["market_verified"] else None,
                           "counts_passing":counts,"undeclared_tickers":unknown,"instruments":coverage}
        if counts["ACTIVE"]<minimum_active or any(not row["passed"] for row in coverage) or unknown:
            codes.append("INSUFFICIENT_LISTING_COVERAGE")
        if counts["INACTIVE"]==0:
            codes.append("NO_VERIFIED_INACTIVE_TICKER")
        splits = _splits(table(paths["actions"]),raw,adjusted,calendar,basis,split_tolerance,tick)
        doc["confirmed_splits"] = splits
        if not splits or not all(row["passed"] for row in splits):
            codes.append("SPLITS_NOT_VALIDATED")
        raw["close_mxn"], fx_rows = _fx(raw,rates,calendar)
        late_fix = sum(row["fix_available_at_primary_close"] is False for row in fx_rows)
        doc["sic_fix_timing"] = {"basis":"PRIMARY_USD_MINUS_BANXICO_FIX_IN_MINUTES","rows":fx_rows,
                                 "count_fix_published_after_close":late_fix}
        if has_usd and (not fx_rows or any(row["close_minus_fix_minutes"] is None for row in fx_rows)):
            codes.append("INSUFFICIENT_FIX_TIMING_EVIDENCE")
        if late_fix:
            codes.append("FIX_PUBLISHED_AFTER_PRIMARY_CLOSE")
        overlap = _overlap(raw,reference,conflicts,universe,calendar,basis,minimum_overlap,minimum_coverage,
                           minimum_corr,max_mae_mxn)
        doc["reference_overlap"] = overlap
        if not overlap["instruments"] or not all(row["passed"] for row in overlap["instruments"]):
            codes.append("REFERENCE_OVERLAP_REJECTED")
    except (ValueError,KeyError,OSError,TypeError,ArithmeticError) as error:
        codes.append("INVALID_PROVIDER_INPUT:" + str(error))
    doc["status"] = "FAIL" if codes else "PASS"
    doc["codes"] = sorted(set(codes))
    return doc
