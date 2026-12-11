"""Map eligible point-in-time marks into the optimizer's priced contracts."""
from dataclasses import replace
from decimal import Decimal
import pandas as pd
from .data import blocked_events, fx_quote, instant, timestamps
from .optimizer import quote


def listing_vintage(universe, as_of_date, cutoff):
    required={"ticker","issuer","instrument_type","valid_from","known_at"}
    if not required.issubset(universe):
        raise ValueError("INVALID_UNIVERSE_SCHEMA")
    known = timestamps(universe["known_at"])
    visible = universe.loc[known <= instant(cutoff)].copy()
    visible["valid_from"] = pd.to_datetime(visible["valid_from"])
    visible = visible.loc[visible.valid_from <= pd.Timestamp(as_of_date)].copy()
    if visible.empty:
        return visible
    visible["_known"] = known.loc[visible.index]
    keys = ["ticker","valid_from"]
    latest = visible.groupby(keys)["_known"].transform("max")
    visible = visible.loc[visible._known.eq(latest)]
    if visible.duplicated(keys).any():
        raise ValueError("AMBIGUOUS_LISTING_VINTAGE")
    return visible.drop(columns="_known")


def origin_quotes(snapshot, universe, rates, corporate_actions, rules, as_of_date, cutoff, horizon_end,
                  allowed_core=None, observed=False):
    at=pd.Timestamp(as_of_date)
    u=listing_vintage(universe, as_of_date, cutoff)
    if "valid_through" in u:
        end=pd.to_datetime(u["valid_through"])
        u=u.loc[end.isna() | (end>=at)]
    if u.duplicated("ticker").any():
        raise ValueError("AMBIGUOUS_ACTIVE_INSTRUMENT")
    allowed=u.loc[u.instrument_type.eq("EQUITY")].set_index("ticker")
    banned=blocked_events(corporate_actions,as_of_date,horizon_end,cutoff,rules["cash_dividends_reproduced"])
    prices=snapshot.loc[snapshot.date.eq(at)]
    result=[]
    for bar in prices.itertuples():
        if bar.ticker not in allowed.index or bar.ticker in banned or bar.fill_state!="ADMITTED":
            continue
        item=allowed.loc[bar.ticker]
        if pd.isna(item.issuer) or not str(item.issuer).strip():
            raise ValueError("INVALID_ISSUER")
        try:
            fx=Decimal(str(fx_quote(rates,as_of_date,cutoff,bar.currency)))
        except ValueError as error:
            if str(error) != "FX_MISSING_OR_AMBIGUOUS":
                raise
            continue
        q=quote(bar.ticker,str(item.issuer),bar.market_bucket,Decimal(str(bar.close))*fx,rules,
                Decimal(str(bar.bid))*fx,Decimal(str(bar.ask))*fx,int(bar.bid_qty),int(bar.ask_qty),observed)
        result.append(replace(q,core_candidate=allowed_core is None or q.ticker in allowed_core))
    return tuple(result)
