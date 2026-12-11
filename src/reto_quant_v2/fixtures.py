"""Deterministic fixtures with no provider data."""
from dataclasses import replace
from datetime import date,timedelta
from decimal import Decimal as D
import numpy as np
from .optimizer import quote


def synthetic(rows=245,n=32,regime="null",seed=20261115,*,prefix_stable=False):
    if regime not in {"null","linear","interaction"}:
        raise ValueError("UNKNOWN_SYNTHETIC_REGIME")
    if prefix_stable:
        noise_seed,common_seed = np.random.SeedSequence(seed).spawn(2)
        rng, common_rng = np.random.default_rng(noise_seed), np.random.default_rng(common_seed)
    else:
        rng = common_rng = np.random.default_rng(seed)
    scale=np.linspace(.007,.013,n)
    noise=rng.normal(0,scale,(rows,n))
    common=common_rng.normal(0,.003,(rows,1))
    ret=noise+common
    for t in range(1,rows):
        if regime=="linear":
            ret[t]+=.42*ret[t-1]
        elif regime=="interaction":
            ret[t]+=.58*ret[t-1]*(scale/scale.mean()-.7)
    return ret


def catalogue(n,rules):
    quotes=[]
    # The compact synthetic selector starts with eight screened core candidates.
    # Other names remain observable to the cross-sectional ML transform.
    for i in range(n):
        px=D(20+i*4)
        bucket="Local" if i<6 or i>=8 else "SIC"
        bid,ask=px-D(".01"),px+D(".01")
        item=quote(f"SYN{i:02}",f"ISSUER{i:02}",bucket,px,rules,bid,ask,100000,100000)
        quotes.append(replace(item,core_candidate=i<8))
    return quotes


def snapshot(rows=245,n=32,regime="null",seed=20261115,*,schema=2):
    start=date(2020,1,2)
    dates=[]
    while len(dates)<rows:
        if start.weekday()<5:
            dates.append(start.isoformat())
        start+=timedelta(days=1)
    if schema not in (1,2):
        raise ValueError("INVALID_FIXTURE_SCHEMA")
    result = {"data_kind":"SYNTHETIC_FIXTURE","generator":regime,"seed":seed,"as_of_date":dates[-1],
              "dates":dates,"returns":synthetic(rows,n,regime,seed,prefix_stable=schema==2).tolist()}
    return result | {"fixture_schema":2} if schema==2 else result
