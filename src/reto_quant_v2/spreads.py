"""Daily OHLC spread proxies and descriptive calibration by market bucket."""
import numpy as np
import pandas as pd

from .data import instant, timestamps


def _logs(high, low, close=None):
    high, low = np.asarray(high, dtype=float), np.asarray(low, dtype=float)
    if high.ndim != 1 or high.shape != low.shape:
        raise ValueError("INVALID_OHLC_SHAPE")
    valid = np.isfinite(high) & np.isfinite(low) & (low > 0) & (high >= low)
    if close is not None:
        close = np.asarray(close, dtype=float)
        if close.shape != high.shape:
            raise ValueError("INVALID_OHLC_SHAPE")
        valid &= np.isfinite(close) & (low <= close) & (close <= high)
    return tuple(np.log(np.where(valid, col, np.nan)) for col in
                 ((high, low) if close is None else (high, low, close)))


def corwin_schultz(high, low):
    """Nonnegative two-session Corwin–Schultz estimates as fractions of price."""
    h, l = _logs(high, low)
    beta = (h[:-1]-l[:-1])**2 + (h[1:]-l[1:])**2
    gamma = (np.maximum(h[:-1], h[1:])-np.minimum(l[:-1], l[1:]))**2
    divisor = 3-2*np.sqrt(2)
    alpha = (np.sqrt(2*beta)-np.sqrt(beta))/divisor - np.sqrt(gamma/divisor)
    return 2*np.tanh(np.maximum(alpha, 0)/2)


def _abdi_ranaldo_moments(high, low, close):
    h, l, c = _logs(high, low, close)
    eta = (h+l)/2
    return (c[:-1]-eta[:-1])*(c[:-1]-eta[1:])


def abdi_ranaldo(high, low, close):
    """Abdi–Ranaldo moment estimate: average products before taking the root."""
    moments = _abdi_ranaldo_moments(high, low, close)
    finite = moments[np.isfinite(moments)]
    return float(2*np.sqrt(max(0., finite.mean()))) if finite.size else None


def usable_bar(high, low, volume):
    return (np.isfinite(high) & np.isfinite(low) & np.isfinite(volume)
            & (low > 0) & (high > low) & (volume > 0))


def spread_estimator(bars, observed=None, *, sessions=None, cutoff=None, ar_window=20):
    """Audit the usable bars and censored quotes. No price proxy is adopted."""
    required = {"date","ticker","market_bucket","currency","high","low","close","volume"}
    if not required <= set(bars) or ar_window < 2:
        raise ValueError("INVALID_SPREAD_BAR_INPUT")
    bars = _as_of(bars, cutoff)
    identities = ["date","ticker","market_bucket","currency"]
    if bars[identities].isna().any().any() or bars.duplicated(identities).any():
        raise ValueError("INVALID_SPREAD_IDENTITIES")
    if sessions is not None:
        calendar = pd.DatetimeIndex(sessions)
        if calendar.hasnans or not calendar.is_unique or not calendar.is_monotonic_increasing:
            raise ValueError("INVALID_TRADING_CALENDAR")
        if not pd.to_datetime(bars.date).isin(calendar).all():
            raise ValueError("SPREAD_DATE_OUTSIDE_CALENDAR")
    observed = None if observed is None else _as_of(observed, cutoff)
    quotes = _observed(observed, None, require_sizes=True)
    result = []
    for (bucket, currency), group in bars.groupby(["market_bucket","currency"], sort=True):
        if (bucket,currency) not in {("Local","MXN"),("SIC","MXN"),("SIC","USD")}:
            raise ValueError("INVALID_SPREAD_IDENTITIES")
        h,l,c,v = group[["high","low","close","volume"]].apply(pd.to_numeric, errors="coerce").to_numpy(float).T
        valid = usable_bar(h,l,v) & np.isfinite(c) & (c >= l) & (c <= h)
        rows = 0 if observed is None else int((observed.market_bucket.eq(bucket) & observed.currency.eq("MXN")).sum())
        bilateral = sum(key[1] == bucket for key in quotes)
        for method in ("CORWIN_SCHULTZ","ABDI_RANALDO"):
            hypothesis = bucket == "SIC" and currency == "MXN" and method == "ABDI_RANALDO"
            result.append({"bucket":bucket, "currency_basis":currency, "method":method,
                           "status":"NOT_ADOPTED" if hypothesis else "REJECTED",
                           "bars":len(group), "usable_bars":int(valid.sum()),
                           "rejected_bars":int((~valid).sum()), "flat_bars":int((h==l).sum()),
                           "zero_volume_bars":int((v==0).sum()),
                           "quote_rows":rows, "bilateral_quotes":bilateral, "missing_or_invalid_quotes":rows-bilateral,
                           "point_bps":None, "low_bps":None, "mid_bps":None, "high_bps":None,
                           "warnings":["PRIMARY_USD_WITHOUT_OBSERVED_SIC_PREMIUM"] if currency=="USD" and not bilateral else []})
    return result


def _v1_descriptive_estimator(bars, observed=None, *, sessions=None, cutoff=None, ar_window=20):
    """Return bps point/low/mid/high by bucket, currency basis and method.

    Uncalibrated intervals describe dispersion across proxies. With matched quotes
    their offsets are empirical quote-minus-proxy quantiles. These are not CIs.
    """
    if ar_window < 2:
        raise ValueError("INVALID_ABDI_RANALDO_WINDOW")
    cols = {"date","ticker","market_bucket","currency","high","low","close"}
    if not cols <= set(bars):
        raise ValueError("MISSING_SPREAD_BAR_COLUMNS")
    bars = _as_of(bars, cutoff)
    bars["date"] = pd.to_datetime(bars.date, format="%Y-%m-%d")
    if (bars[["date","ticker","market_bucket","currency"]].isna().any().any()
            or not bars.market_bucket.isin(["Local","SIC"]).all()
            or not bars.currency.isin(["MXN","USD"]).all()
            or bars.duplicated(["date","ticker","market_bucket","currency"]).any()):
        raise ValueError("INVALID_SPREAD_IDENTITIES")
    index = pd.DatetimeIndex(sessions if sessions is not None else sorted(bars.date.unique()))
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("INVALID_TRADING_CALENDAR")
    if not bars.date.isin(index).all():
        raise ValueError("SPREAD_DATE_OUTSIDE_CALENDAR")
    quotes = _observed(observed, cutoff)
    result = []
    for (bucket, currency), group in bars.groupby(["market_bucket","currency"], sort=True):
        proxies = {"CORWIN_SCHULTZ": [], "ABDI_RANALDO": []}
        for ticker, f in group.groupby("ticker", sort=True):
            h,l,c = f.set_index("date").reindex(index)[["high","low","close"]].to_numpy(dtype=float).T
            cs = corwin_schultz(h,l)
            ar = _abdi_ranaldo_moments(h,l,c)
            ar = pd.Series(ar).rolling(ar_window,min_periods=ar_window).mean().to_numpy()
            for method, series in (("CORWIN_SCHULTZ",cs),("ABDI_RANALDO",2*np.sqrt(np.maximum(ar,0)))):
                proxies[method].extend((ticker,date,float(x*10_000)) for date,x in zip(index[1:],series,strict=True)
                                       if np.isfinite(x))
        for method, values in proxies.items():
            # USD data explicitly represent the primary market. Only quotes for
            # that same identity and bucket, in MXN, can calibrate the SIC premium.
            residuals = [quotes[t,bucket,date]-x for t,date,x in values if (t,bucket,date) in quotes]
            point = float(np.median([x for _,_,x in values])) if values else None
            if residuals:
                interval = np.maximum(0,point+np.quantile(residuals,[.1,.5,.9])).tolist()
            else:
                interval = np.quantile([x for _,_,x in values],[.1,.5,.9]).tolist() if values else [None]*3
            warning = (["PRIMARY_USD_WITHOUT_OBSERVED_SIC_PREMIUM"]
                       if bucket=="SIC" and currency=="USD" and not residuals else [])
            result.append({"bucket":bucket,"currency_basis":currency,"method":method,"proxy_count":len(values),
                           "matched_observed":len(residuals),"proxy_point_bps":point,
                           "point_bps":interval[1],"low_bps":interval[0],"mid_bps":interval[1],"high_bps":interval[2],
                           "interval_kind":"MATCHED_RESIDUAL_QUANTILES" if residuals else "PROXY_DISPERSION",
                           "warnings":warning})
    return result


def _as_of(frame, cutoff):
    if cutoff is None:
        return frame.copy()
    if "available_at" not in frame:
        raise ValueError("SPREAD_CALIBRATION_REQUIRES_AVAILABILITY")
    cut = instant(cutoff)
    max_date = cut.tz_convert("America/Mexico_City").date().isoformat()
    dated = frame.loc[frame.date.astype(str) <= max_date]
    return dated.loc[timestamps(dated.available_at) <= cut].copy()


def _observed(frame, cutoff, *, require_sizes=False):
    if frame is None:
        return {}
    if not {"date","ticker","market_bucket","currency","bid","ask"} <= set(frame):
        raise ValueError("MISSING_OBSERVED_SPREAD_COLUMNS")
    f = _as_of(frame, cutoff)
    f["date"] = pd.to_datetime(f.date,format="%Y-%m-%d")
    f[["bid","ask"]] = f[["bid","ask"]].apply(pd.to_numeric,errors="coerce")
    valid = f.currency.eq("MXN") & np.isfinite(f.bid) & np.isfinite(f.ask) & (f.bid>0) & (f.ask>=f.bid)
    for column in ("bid_qty","ask_qty"):
        if column in f:
            size = pd.to_numeric(f[column],errors="coerce")
            valid &= size.gt(0)
            if require_sizes:
                valid &= np.isfinite(size)
        elif require_sizes:
            valid &= False
    f = f.loc[valid]
    if f.duplicated(["date","ticker","market_bucket"]).any():
        raise ValueError("AMBIGUOUS_OBSERVED_SPREAD")
    return {(r.ticker,r.market_bucket,r.date):(r.ask-r.bid)/((r.ask+r.bid)/2)*10_000 for r in f.itertuples()}
