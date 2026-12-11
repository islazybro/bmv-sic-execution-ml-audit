"""Canonical, point-in-time data contracts and audit-only intake."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Protocol
import json
import re
import numpy as np
import pandas as pd

FIELDS = "date ticker market_bucket currency open high low close volume bid ask bid_qty ask_qty available_at quote_timestamp".split()
NUMERIC = "open high low close volume bid ask bid_qty ask_qty".split()
EVENT_EXCLUSIONS = {"EARNINGS", "CASH_TENDER", "POLICY_C_RESTRICTED"}


class PriceProvider(Protocol):
    def prices(self, as_of_date: str) -> pd.DataFrame: ...


class UniverseProvider(Protocol):
    def universe(self, as_of_date: str) -> pd.DataFrame: ...


class FxProvider(Protocol):
    def rates(self, as_of_date: str) -> pd.DataFrame: ...


@dataclass(frozen=True)
class CorporateAction:
    ticker: str
    kind: str
    effective_date: str
    known_at: str
    ratio: float | None = None


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def table(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={"ticker": str})
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    raise ValueError("UNSUPPORTED_FORMAT")


def instant(value):
    value = pd.Timestamp(value)
    if pd.isna(value) or value.tzinfo is None:
        raise ValueError("TIMESTAMP_REQUIRES_TIMEZONE")
    return value.tz_convert("UTC")


def timestamps(column):
    return pd.Series([instant(v) if pd.notna(v) else pd.NaT for v in column], index=column.index,
                     dtype="datetime64[ns, UTC]")


@dataclass(frozen=True)
class FileProvider:
    price_path: Path
    universe_path: Path | None = None
    fx_path: Path | None = None

    def prices(self, as_of_date):
        frame = table(self.price_path)
        return frame.loc[pd.to_datetime(frame["date"]) <= pd.Timestamp(as_of_date)].copy()

    def universe(self, as_of_date):
        frame = table(self.universe_path)
        cut = pd.Timestamp(as_of_date)
        return frame.loc[pd.to_datetime(frame["valid_from"]) <= cut].copy()

    def rates(self, as_of_date):
        frame = table(self.fx_path)
        return frame.loc[pd.to_datetime(frame["date"]) <= pd.Timestamp(as_of_date)].copy()


def validate_prices(frame, as_of_date, cutoff, stale="30min", session_timezone="America/Mexico_City"):
    cutoff = instant(cutoff)
    if cutoff.tz_convert(session_timezone).date().isoformat() != as_of_date:
        raise ValueError("CUTOFF_SESSION_MISMATCH")
    if missing := sorted(set(FIELDS) - set(frame)):
        raise ValueError(f"MISSING_COLUMNS:{','.join(missing)}")
    f = frame[FIELDS].copy().reset_index(drop=True)
    f["date"] = pd.to_datetime(f["date"], format="%Y-%m-%d", errors="raise")
    if f.duplicated(["date", "ticker"]).any():
        raise ValueError("DUPLICATE_INSTRUMENT_SESSION")
    available, quote_time = timestamps(f["available_at"]), timestamps(f["quote_timestamp"])
    if (f["date"] > pd.Timestamp(as_of_date)).any() or (available > cutoff).any() or (quote_time > cutoff).any():
        raise ValueError("FUTURE_OBSERVATION")
    session_day = f["date"].dt.date
    price_known_after_session = available.dt.tz_convert(session_timezone).dt.date >= session_day
    same_quote_session = quote_time.dt.tz_convert(session_timezone).dt.date == session_day
    for c in NUMERIC:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    p = f[["open","high","low","close"]]
    bad_ohlc = (~np.isfinite(p).all(axis=1) | (p <= 0).any(axis=1) |
                (f.low > f[["open","close"]].min(axis=1)) | (f.high < f[["open","close"]].max(axis=1)))
    invalid = (bad_ohlc | available.isna() | ~price_known_after_session | f.date.isna() |
               ~np.isfinite(f.volume) | (f.volume < 0) | ~f.currency.isin(["MXN","USD"]) |
               ~f.market_bucket.isin(["Local","SIC"]) | f.ticker.fillna("").str.strip().eq(""))
    sides = f[["bid","ask","bid_qty","ask_qty"]]
    incomplete = ~np.isfinite(sides).all(axis=1) | (sides <= 0).any(axis=1) | (f.bid > f.ask) | ~same_quote_session
    quote_max_age=pd.Timedelta(stale)
    incomplete |= quote_time.isna() | ((available - quote_time) > quote_max_age) | (quote_time > available)
    incomplete |= f.date.eq(pd.Timestamp(as_of_date)) & ((cutoff-quote_time)>quote_max_age)
    f["price_state"] = np.where(invalid, "INVALID_PRICE", "ADMITTED")
    f["fill_state"] = np.where(invalid | incomplete, "MISSING_SIDE_NO_FILL", "ADMITTED")
    f["spread_bps"] = ((f.ask - f.bid) / ((f.ask + f.bid)/2) * 10000).where(f.fill_state.eq("ADMITTED"))
    return f


def permission(metadata):
    """Status and evidence are declarations. The audit exposes them; it grants no license."""
    identity = re.sub(r"[^a-z0-9]", "", str(metadata.get("source", "")).lower())
    if not identity or "sibolsa" in identity or metadata.get("license_status") != "VERIFIED":
        return "LICENSE_NOT_VERIFIED"
    if metadata.get("holdout_status") != "CLEAN" or not metadata.get("license_evidence"):
        return "HOLDOUT_OR_EVIDENCE_NOT_VERIFIED"
    if metadata.get("fit_policy") != "ALLOW":
        return "FIT_NOT_AUTHORIZED"
    return "ADMITTED"


def ingest(path, metadata_path, as_of_date, cutoff):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    path_hash = sha(path)
    if metadata.get("sha256") != path_hash:
        raise ValueError("SOURCE_HASH_MISMATCH")
    f = validate_prices(table(path), as_of_date, cutoff)
    admitted=f.loc[f.price_state.eq("ADMITTED")]
    n = admitted["ticker"].nunique()
    n_origin=admitted.loc[admitted.date.eq(pd.Timestamp(as_of_date)), "ticker"].nunique()
    statuses = []
    if n_origin < 30 or f.price_state.ne("ADMITTED").any():
        statuses.append("QUALITY_REJECTED")
    gate = permission(metadata)
    if gate != "ADMITTED":
        statuses.append(gate)
    if f.date.between("2026-01-01", "2026-10-31").any():
        statuses.append("CONTAMINATED_JAN_OCT_2026")
    return {
        "source_sha256": path_hash, "metadata_sha256": sha(metadata_path), "distinct_admitted": int(n),
        "distinct_admitted_at_origin": int(n_origin),
        "rows": len(f), "invalid_price_rows": int(f.price_state.ne("ADMITTED").sum()),
        "nonfillable_rows": int(f.fill_state.ne("ADMITTED").sum()), "as_of_date": as_of_date,
        "statuses": statuses, "fit_allowed_on_full_input": not statuses,
        "holdout_status": "CONTAMINATED" if "CONTAMINATED_JAN_OCT_2026" in statuses else metadata.get("holdout_status"),
        "mode": "VALIDATION_ONLY",
    }


def blocked_events(events, as_of_date, horizon_end, cutoff, cash_dividends_reproduced=False):
    known = instant(cutoff)
    if pd.Timestamp(horizon_end) < pd.Timestamp(as_of_date):
        raise ValueError("INVALID_HORIZON")
    exclusion = EVENT_EXCLUSIONS if cash_dividends_reproduced else EVENT_EXCLUSIONS | {"EX_DIVIDEND"}
    return {ev.ticker for ev in events
            if instant(ev.known_at) <= known and as_of_date <= ev.effective_date <= horizon_end and ev.kind in exclusion}


def split_adjustment(events, ticker, as_of_date, cutoff, dates):
    """Price scale at the origin; future or unpublished splits cannot affect history."""
    known = instant(cutoff)
    factors = np.ones(len(dates))
    for event in events:
        if (event.ticker == ticker and event.kind in {"SPLIT","REVERSE_SPLIT"}
                and event.effective_date <= as_of_date and instant(event.known_at) <= known):
            if event.ratio is None or not np.isfinite(event.ratio) or event.ratio <= 0:
                raise ValueError("INVALID_SPLIT_RATIO")
            factors[np.asarray(dates, dtype="datetime64[D]") < np.datetime64(event.effective_date)] /= event.ratio
    return factors


def return_panel(frame, sessions, tickers, support="strict"):
    index = pd.DatetimeIndex(sessions)
    if support not in {"strict","sparse"} or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("INVALID_SUPPORT_OR_CALENDAR")
    f = frame.loc[frame.price_state.eq("ADMITTED")]
    panel = f.pivot(index="date",columns="ticker",values="close").reindex(index=index,columns=tickers)
    ret = panel.pct_change(fill_method=None).iloc[1:]
    if support == "strict" and not np.isfinite(ret.to_numpy()).all():
        raise ValueError("INSUFFICIENT_CONTIGUOUS_SUPPORT")
    return ret, ret.notna().sum(axis=1)


def fx_quote(rates, session, cutoff, currency):
    if currency == "MXN":
        return 1.0
    if currency != "USD":
        raise ValueError("UNSUPPORTED_CURRENCY")
    known = timestamps(rates["available_at"])
    eligible = rates.loc[(rates["date"].astype(str)==session) & (known<=instant(cutoff)), "usd_mxn"]
    if len(eligible)!=1 or not np.isfinite(float(eligible.iloc[0])) or float(eligible.iloc[0])<=0:
        raise ValueError("FX_MISSING_OR_AMBIGUOUS")
    return float(eligible.iloc[0])
