"""Integer tournament selector and hard admission gates."""
from dataclasses import dataclass
from decimal import Decimal as D, ROUND_FLOOR
from itertools import combinations, product
import numpy as np
from scipy.special import ndtr
from .risk import cvar95


@dataclass(frozen=True)
class Quote:
    ticker: str
    issuer: str
    bucket: str
    price_mxn: D
    buy_rate: D
    sell_rate: D
    spread_bps: float | None
    executable: bool = True
    bid_qty: int | None = None
    ask_qty: int | None = None
    core_candidate: bool = True


def quote(ticker,issuer,bucket,price_mxn, rules, bid=None,ask=None, bid_qty=None,ask_qty=None, observed=False):
    if bucket not in rules["fee_bps"]:
        raise ValueError("UNKNOWN_BUCKET")
    sides=(bid,ask,bid_qty,ask_qty)
    valid=all(x is not None and np.isfinite(float(x)) and float(x)>0 for x in sides) and float(bid)<=float(ask)
    spread=20000*(float(ask)-float(bid))/(float(ask)+float(bid)) if valid else None
    fee=D(rules["fee_bps"][bucket])/10000
    if observed and valid:
        mid=(D(str(ask))+D(str(bid)))/2
        explicit=D(rules["observed_commission_iva_bps"])/10000
        buy=explicit+(D(str(ask))-mid)/mid
        sell=explicit+(mid-D(str(bid)))/mid
    else:
        buy=sell=fee
    return Quote(ticker,issuer,bucket,D(str(price_mxn)),buy,sell,spread,bool(valid),bid_qty,ask_qty)


def allocations(size):
    if size==2:
        return [(D(".495"),D(".505")),(D(".5"),D(".5")),(D(".505"),D(".495"))]
    return [tuple(D(i)/20 for i in t) for t in product(range(1,11),repeat=3) if sum(t)==20]+[(D(1)/3,)*3]


def plans(quotes,rules,blocked=()):
    capital=D(rules["capital_mxn"])
    cap=capital*D(rules["max_single_issuer"])
    threshold=float(rules["sic_max_spread_bps"])
    eligible=[q for q in sorted(quotes,key=lambda t:t.ticker) if q.executable and q.ticker not in blocked and q.price_mxn>0]
    core=[q for q in eligible if q.core_candidate and (q.bucket=="Local" or (
        q.spread_bps is not None and q.spread_bps<threshold))]
    local=sorted((q for q in eligible if q.bucket=="Local"),key=lambda q:(q.price_mxn,q.ticker))
    seen=set()
    for size in (2,3):
        for group in combinations(core,size):
            if len({q.issuer for q in group})!=size:
                continue
            used={q.issuer for q in group}
            sat=[]
            for q in local:
                if q.issuer not in used:
                    sat.append(q)
                    used.add(q.issuer)
                if len(sat)==3:
                    break
            if len(sat)!=3 or len(used)<rules["min_distinct_equities"]:
                continue
            sat_cost=sum(q.price_mxn*(1+q.buy_rate) for q in sat)
            for weights in allocations(size):
                amount=(capital-sat_cost)/(1+sum(q.buy_rate*w for q,w in zip(group,weights,strict=True)))
                shares=tuple(int((min(amount*w,cap)/q.price_mxn).to_integral_value(rounding=ROUND_FLOOR))
                             for q,w in zip(group,weights,strict=True))
                if min(shares)<=0 or any(q.ask_qty is not None and shares[i]>q.ask_qty for i,q in enumerate(group)):
                    continue
                if any(q.ask_qty is not None and q.ask_qty<1 for q in sat):
                    continue
                values=[q.price_mxn*k for q,k in zip(group,shares,strict=True)]
                all_values=values+[q.price_mxn for q in sat]
                basket=(*group,*sat)
                entry=sum(q.buy_rate*v for q,v in zip(basket,all_values,strict=True))
                cash=capital-sum(all_values)-entry
                if sum(values)<capital*D(rules["core_min"]) or not 0<=cash<=capital*D(rules["cash_max"]):
                    continue
                counts=dict(zip([q.ticker for q in basket],(*shares,1,1,1),strict=True))
                key=tuple(sorted(counts.items()))
                if key in seen:
                    continue
                seen.add(key)
                yield {"shares":counts,"cash_mxn":cash,"entry_cost_mxn":entry,"core":[q.ticker for q in group],
                       "satellites":[q.ticker for q in sat],"notional":dict(zip(counts,all_values,strict=True))}


def net_return(plan, terminal, quotes, rules):
    capital=float(rules["capital_mxn"])
    weights=np.array([float(plan["notional"].get(q.ticker,0))/capital*(1-float(q.sell_rate)) for q in quotes])
    held = weights != 0
    return np.asarray(terminal)[..., held] @ weights[held]+float(plan["cash_mxn"])/capital-1


def select(quotes, terminal, threshold, rules, budget, blocked=(), bandwidth=.005):
    q=list(quotes)
    if len({x.ticker for x in q})!=len(q) or bandwidth<=0:
        raise ValueError("INVALID_SELECTOR_INPUT")
    terminal=np.asarray(terminal)
    threshold=np.atleast_2d(np.asarray(threshold))
    if terminal.shape!=(threshold.shape[1],len(q)) or not len(terminal) or not np.isfinite(terminal).all() or not np.isfinite(threshold).all() or np.any(terminal<=0):
        raise ValueError("INVALID_SCENARIO_PANEL")
    stress=np.maximum(0,np.quantile(1-terminal*(1-np.array([float(x.sell_rate) for x in q])),.99,axis=0))
    shock=dict(zip([x.ticker for x in q],stress,strict=True))
    capital=float(rules["capital_mxn"])
    winner=None
    for p in plans(q,rules,blocked):
        max_stress=max(float(value)/capital*shock[t] for t,value in p["notional"].items())
        if max_stress>budget:
            continue
        net=net_return(p,terminal,q,rules)
        risk=float(cvar95(net))
        if risk>budget:
            continue
        by_mix=ndtr((net[None,:]-threshold)/bandwidth).mean(axis=1)
        score=float(by_mix.mean())
        if winner is None or score>winner["score"]:
            winner=p | {"score":score,"score_posterior_worst":float(by_mix.min()),"selection_cvar95":risk,
                        "max_weighted_stress":max_stress,
                        "weights":{ticker:float(value)/capital for ticker,value in p["notional"].items()}}
    return winner


def wilson(hits,n):
    if n<1 or not 0<=hits<=n:
        raise ValueError("INVALID_EVALUATION_COUNTS")
    if hits==0:
        return 0.0
    p=hits/n
    z=1.959963984540054
    denom=1+z*z/n
    return max(0.,(p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/denom)


def stop_gate(net, threshold, entrants, ruin_limit, min_trials=1):
    net, threshold = np.asarray(net),np.asarray(threshold)
    if entrants<5 or min_trials<1 or net.ndim!=1 or net.shape!=threshold.shape or not np.isfinite(net).all() or not np.isfinite(threshold).all():
        raise ValueError("INVALID_EVALUATION_PANEL")
    if len(net)<min_trials:
        return {"podium_hits":int((net>threshold).sum()),"n_trials":len(net),"field_n":entrants,
                "min_trials":min_trials,"wilson_low":None,"uniform":3/entrants,"ruin":None,"cvar95":None,
                "codes":["INSUFFICIENT_POWER"],"passed":False}
    hits=int((net>threshold).sum())
    lower=wilson(hits,len(net))
    ruin=float(np.mean(net<-.10))
    codes=[code for fails,code in ((lower<=3/entrants,"WILSON_NOT_ABOVE_RANDOM"),(ruin>ruin_limit,"RUIN_LIMIT_EXCEEDED")) if fails]
    return {"podium_hits":hits,"n_trials":len(net),"field_n":entrants,"min_trials":min_trials,"wilson_low":lower,"uniform":3/entrants,
            "ruin":ruin,"cvar95":float(cvar95(net)),"codes":codes,"passed":not codes}


def intra_tournament(gap_vs_third, ratchet_threshold, expected_podium_increase,
                     full_turnover_cost_mxn, capital, extra_margin=.003, ratchet="cash"):
    if ratchet not in {"cash","min_variance","disabled"} or full_turnover_cost_mxn<0 or capital<=0:
        raise ValueError("INVALID_DYNAMIC_POLICY")
    # The user can replace the conservative one-for-one cost-to-probability hurdle.
    hurdle=extra_margin+full_turnover_cost_mxn/capital
    if ratchet!="disabled" and gap_vs_third>=ratchet_threshold:
        return "RATCHET_"+ratchet.upper()
    return "ROTATE" if expected_podium_increase>hurdle else "HOLD"
