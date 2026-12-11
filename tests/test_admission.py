import pandas as pd
from reto_quant_v2.admission import origin_quotes
from reto_quant_v2.configuration import config
from reto_quant_v2.data import CorporateAction,validate_prices

DAY="2026-11-13"
NOW=DAY+"T15:00:00-06:00"
PRE=DAY+"T14:57:00-06:00"


def test_origin_admission_excludes_only_known_event_and_uses_published_fx():
    rows=[dict(date=DAY,ticker=t,market_bucket="SIC",currency="USD",open=10.,high=11.,low=9.,close=10.,
          volume=1000,bid=9.99,ask=10.01,bid_qty=1000,ask_qty=1000,available_at=PRE,quote_timestamp=PRE)
          for t in ("TRADE","EARLY","UNKNOWN","ETF")]
    universe=pd.DataFrame([dict(ticker=r["ticker"],issuer=r["ticker"],instrument_type="ETF" if r["ticker"]=="ETF" else "EQUITY",
        valid_from="2024-01-01",known_at=PRE) for r in rows])
    events=[CorporateAction("EARLY","EARNINGS","2026-11-16",PRE),
        CorporateAction("UNKNOWN","EARNINGS","2026-11-16",DAY+"T17:00:00-06:00")]
    fx=pd.DataFrame([dict(date=DAY,available_at=PRE,usd_mxn=18.5)])
    out=origin_quotes(validate_prices(pd.DataFrame(rows),DAY,NOW),universe,fx,events,config("tournament"),DAY,NOW,"2026-12-04")
    assert [q.ticker for q in out]==["TRADE","UNKNOWN"]
    assert all(q.price_mxn==185 and q.spread_bps<25 for q in out)
