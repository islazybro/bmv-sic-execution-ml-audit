"""Point-in-time windows shared by rolling, defensive and pre-commit decisions."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .admission import listing_vintage, origin_quotes
from .data import fx_quote, instant, permission, return_panel, split_adjustment, timestamps, validate_prices


@dataclass(frozen=True)
class History:
    returns: np.ndarray
    tickers: tuple


def calendar(dates):
    index = pd.DatetimeIndex(dates)
    if index.tz is not None or index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("INVALID_TRADING_CALENDAR")
    return tuple(index.strftime("%Y-%m-%d"))


class FixturePanel:
    """Compatibility adapter for legacy dense synthetic fixtures with a fixed catalogue."""
    kind = "SYNTHETIC_FIXTURE"
    supports_friction = False

    def __init__(self, returns, quotes, dates=None):
        self.values = np.asarray(returns, dtype=float)
        self.catalogue = tuple(quotes)
        self.tickers = tuple(q.ticker for q in quotes)
        if self.values.ndim != 2 or self.values.shape[1] != len(self.tickers) or np.isinf(self.values).any():
            raise ValueError("INVALID_ROLLING_PANEL")
        self.dates = calendar(dates) if dates is not None else tuple(range(len(self.values)))
        if len(self.dates) != len(self.values):
            raise ValueError("INVALID_TRADING_CALENDAR")

    def quotes(self, origin, end, rules):
        return self.catalogue

    def history(self, origin, first=0):
        return History(self.values[first:origin + 1], self.tickers)

    def friction_at(self, origin):
        return {}


class PointInTimePanel:
    """A local historical panel with an explicit session clock and universe vintages."""

    def __init__(self, bars, universe, rates, actions, sessions, cutoffs, *, kind, metadata=None,
                 core_tickers=None, observed_costs=False):
        if kind not in {"SYNTHETIC_FIXTURE", "LICENSED_RESEARCH"}:
            raise ValueError("INVALID_PANEL_KIND")
        if kind != "SYNTHETIC_FIXTURE" and (metadata is None or permission(metadata) != "ADMITTED"):
            raise ValueError("REAL_WINDOW_NOT_AUTHORIZED")
        self.kind = kind
        self.supports_friction = True
        self.dates = calendar(sessions)
        self.cutoffs = tuple(map(instant, cutoffs))
        if len(self.dates) != len(self.cutoffs) or any(
            c.tz_convert("America/Mexico_City").date().isoformat() != d
            for d, c in zip(self.dates, self.cutoffs, strict=True)
        ):
            raise ValueError("CUTOFF_SESSION_MISMATCH")
        # Only declared identities define the column axes. Unknown future securities get
        # all-NaN columns before listing and never enter origin output or cross-section.
        self.tickers = tuple(sorted(universe["ticker"].dropna().unique()))
        self.raw = bars.copy().reset_index(drop=True)
        self.raw_dates = pd.to_datetime(self.raw["date"],format="%Y-%m-%d",errors="coerce")
        self.universe = universe.copy().reset_index(drop=True)
        self.rates = rates.copy()
        self.actions = tuple(actions)
        self.core_tickers = core_tickers
        self.observed_costs = observed_costs

    @lru_cache(maxsize=32)
    def snapshot(self, origin, first=0):
        date, cut = self.dates[origin], self.cutoffs[origin]
        # Ignore later rows before parsing their timestamps or quantities.
        bounded = self.raw.loc[self.raw_dates.between(self.dates[first], date)].copy()
        bar_known = timestamps(bounded["available_at"])
        quote_known = timestamps(bounded["quote_timestamp"])
        bounded = bounded.loc[bar_known.isna() | (bar_known <= cut)].copy()
        bounded.loc[quote_known.loc[bounded.index] > cut, ["bid", "ask", "bid_qty", "ask_qty", "quote_timestamp"]] = None
        return validate_prices(bounded, date, cut)

    def quotes(self, origin, end, rules):
        return origin_quotes(self.snapshot(origin, origin), self.universe, self.rates, self.actions, rules,
                             self.dates[origin], self.cutoffs[origin], self.dates[end],
                             allowed_core=self.core_tickers, observed=self.observed_costs)

    def listed_rows(self, frame, origin):
        known = listing_vintage(self.universe,self.dates[origin],self.cutoffs[origin])
        if frame.empty or known.empty:
            return frame.iloc[:0]
        bounds = known.reindex(columns=["ticker","valid_from","valid_through"]).copy()
        bounds["valid_through"] = pd.to_datetime(bounds.valid_through)
        joined = frame[["ticker","date"]].assign(row=frame.index).merge(bounds,on="ticker")
        active = joined.date.ge(joined.valid_from) & (joined.valid_through.isna() | joined.date.le(joined.valid_through))
        return frame.loc[frame.index.isin(joined.loc[active,"row"])]

    @lru_cache(maxsize=512)
    def history(self, origin, first=0):
        # Include the close immediately before the requested first return.
        start = max(0, first - 1)
        f = self.listed_rows(self.snapshot(origin, start), origin).copy()
        f['close'] = f.close.astype(float)
        cut = self.cutoffs[origin]
        affected = {a.ticker for a in self.actions if a.kind in {"SPLIT","REVERSE_SPLIT"}
                    and a.effective_date<=self.dates[origin] and instant(a.known_at)<=cut}
        for ticker, group in f.loc[f.ticker.isin(affected)].groupby("ticker", sort=False):
            scale = split_adjustment(self.actions, ticker, self.dates[origin], cut, group["date"])
            f.loc[group.index, "close"] = group["close"].to_numpy() * scale
        for d, group in f.loc[f.currency.eq("USD")].groupby("date", sort=False):
            try:
                rate = fx_quote(self.rates, d.date().isoformat(), cut, "USD")
            except ValueError:
                f.loc[group.index, "price_state"] = "INVALID_PRICE"
            else:
                f.loc[group.index, "close"] *= rate
        matrix, _ = return_panel(f, self.dates[start:origin + 1], self.tickers, support="sparse")
        values = matrix.to_numpy()
        if first == 0:
            values = np.vstack((np.full(len(self.tickers), np.nan), values))
        return History(values, self.tickers)

    @lru_cache(maxsize=256)
    def friction_at(self, origin):
        f = self.listed_rows(self.snapshot(origin, origin), origin)
        return {r.ticker: (r.open, r.high, r.low, r.close, r.volume, r.fill_state, r.spread_bps, r.market_bucket)
                for r in f.itertuples() if r.price_state == "ADMITTED"}
