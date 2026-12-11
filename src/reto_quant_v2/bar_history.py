"""Pure partition of listing history and attribution of a price basis."""
from datetime import date
from decimal import Decimal


SOURCE_BY_BASIS = {
    ("Local", "MXN"): "BMV_MXN",
    ("SIC", "MXN"): "SIC_MXN",
    ("SIC", "USD"): "PRIMARY_USD_X_FIX",
}


def price_source(market_bucket, currency):
    """Caller supplies the verified listing class and native quotation currency."""
    try:
        return SOURCE_BY_BASIS[market_bucket, currency]
    except KeyError as exc:
        raise ValueError("UNSUPPORTED_PRICE_BASIS") from exc


def _phantom_trailing_bar(row, terminal_close):
    """Value/volume predicate only; listing_bar_state applies the date boundary."""
    try:
        close = Decimal(str(terminal_close))
        return (close.is_finite() and close > 0 and Decimal(str(row["volume"])) == 0
                   and all(Decimal(str(row[k])) == close for k in ("open","high","low","close")))
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return False


def listing_bar_state(row, valid_through, terminal_close):
    day = date.fromisoformat(row["date"])
    boundary = date.fromisoformat(valid_through)
    if day <= boundary:
        return "LISTED"
    phantom = _phantom_trailing_bar(row, terminal_close)
    return "PHANTOM" if phantom else "OUT_OF_VALIDITY_ANOMALY"


def partition_listing_bars(bars, valid_through):
    """Retain the supplied order; require a proven boundary close to trim a tail."""
    bars = tuple(bars)
    dates = [row["date"] for row in bars]
    if len(set(dates)) != len(dates):
        raise ValueError("DUPLICATE_BAR_DATE")
    terminal = next((row["close"] for row in bars if row["date"] == valid_through), None)
    result = {"LISTED":[], "PHANTOM":[], "OUT_OF_VALIDITY_ANOMALY":[]}
    for row in bars:
        result[listing_bar_state(row, valid_through, terminal)].append(row)
    return result
