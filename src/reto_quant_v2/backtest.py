"""Rolling forecasts based on each origin's tradable universe and observable history."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import norm

from . import ml
from .configuration import profile
from .friction_ml import FrictionModel
from .fundamental import FundamentalSignal
from .optimizer import intra_tournament, net_return, select, stop_gate
from .panel import FixturePanel, PointInTimePanel
from .risk import covariance, fit_future, min_variance
from .rivals_posterior import posterior_q3
from .shadow import canonical, digest


@dataclass(frozen=True)
class Origin:
    quotes: tuple
    history: np.ndarray
    friction: dict
    eligible: tuple
    unavailable_risk: tuple


def risk_support(quotes, history, minimum):
    """Select supported series without filling or skipping missing observations in blocks."""
    indices = {t:i for i,t in enumerate(history.tickers)}
    complete = np.ones(len(history.returns),dtype=bool)
    qualified, rejected, columns = [], [], []
    for q in sorted(quotes,key=lambda q:q.ticker):
        column = indices[q.ticker]
        valid = complete & np.isfinite(history.returns[:,column])
        if valid.sum() < minimum:
            rejected.append(q.ticker)
            continue
        complete = valid
        qualified.append(q)
        columns.append(column)
    return tuple(qualified), history.returns[:,columns], tuple(rejected)


class RollingTournamentBacktester:
    def __init__(self,rules,families,quotes=None,entrants=500,profile_name="codo_eficiente",budget=None,
                 posterior=None):
        self.rules = rules
        self.families = families
        self.fixture_catalogue = tuple(quotes or ())
        self.entrants = entrants
        self.budget, self.ruin = profile(rules,profile_name,budget)
        self.risk_window = int(rules.get("risk_window",120))
        self.ml_min_window = int(rules.get("ml_min_window",504))
        self.fixture_min_window = int(rules.get("fixture_ml_min_window",100))
        self.min_trials = int(rules["profiles"][profile_name].get("min_trials",rules.get("min_trials",256)))
        self.friction_probability = float(rules.get("friction_max_probability",.65))
        self.friction_min_samples = int(rules.get("friction_min_samples",60))
        self.posterior = posterior
        if entrants<5 or not 60<=self.risk_window<=120 or self.ml_min_window<504 or self.fixture_min_window<60:
            raise ValueError("INVALID_BACKTEST_PROTOCOL")
        if self.min_trials < 1 or not 0<=self.friction_probability<=1 or self.friction_min_samples<1:
            raise ValueError("INVALID_BACKTEST_PROTOCOL")

    def threshold(self,terminal,seed):
        market = np.mean(terminal-1,axis=1)
        return posterior_q3(market,self.entrants,self.families,self.posterior,seed,self.rules["nu"])

    @lru_cache(maxsize=512)
    def state(self,panel,i,end,first=0):
        universe = tuple(panel.quotes(i,end,self.rules))
        friction = self.friction(panel,first).predict(i,sorted(q.ticker for q in universe)) if panel.supports_friction else {
            "state":"FIXTURE_NO_QUOTE_HISTORY","probabilities":{}}
        bad = sorted(t for t,p in friction["probabilities"].items() if p>self.friction_probability)
        eligible = [q for q in universe if q.ticker not in bad]
        history = panel.history(i,max(0,i+1-self.risk_window))
        quotes, matrix, missing = risk_support(eligible,history,max(21,int(np.ceil(.75*self.risk_window))))
        return Origin(quotes,matrix,friction | {"excluded":bad},tuple(sorted(q.ticker for q in universe)),missing)

    @lru_cache(maxsize=8)
    def signal(self,panel,first=0):
        window = self.fixture_min_window if panel.kind=="SYNTHETIC_FIXTURE" else self.ml_min_window
        return FundamentalSignal(panel,window,first)

    @lru_cache(maxsize=8)
    def friction(self,panel,first=0):
        return FrictionModel(panel,float(self.rules["sic_max_spread_bps"]),min_samples=self.friction_min_samples,first=first)

    def defensive_weights(self,history,quotes=None):
        quotes = self.fixture_catalogue if quotes is None else quotes
        bound = float(self.rules["sic_max_spread_bps"])
        eligible = [q for q in quotes if q.executable and (q.bucket!="SIC" or
                    (q.spread_bps is not None and q.spread_bps<bound))]
        h = history[-self.risk_window:]
        qs,x,_ = risk_support(eligible,_matrix(h,quotes),max(21,int(np.ceil(.75*self.risk_window))))
        if len({q.issuer for q in qs})<5:
            raise ValueError("INSUFFICIENT_DEFENSIVE_UNIVERSE")
        s = covariance(x)
        indices = sorted(range(len(qs)),key=lambda j:(s[j,j],qs[j].ticker))[:15]
        issuers = [qs[j].issuer for j in indices]
        if len(set(issuers))<5:
            raise ValueError("INSUFFICIENT_DEFENSIVE_UNIVERSE")
        groups = [tuple(j for j,s in enumerate(issuers) if s==issuer) for issuer in sorted(set(issuers))]
        cap = float(self.rules["max_single_issuer"])
        w, cert = min_variance(s[np.ix_(indices,indices)],upper=cap,groups=groups,group_caps=[cap]*len(groups))
        by_ticker = {qs[j].ticker:w[k] for k,j in enumerate(indices)}
        return np.array([by_ticker.get(q.ticker,0.) for q in quotes]),cert

    def simulate(self,history,horizon,count,seed,mode):
        return fit_future(history,horizon,count,seed,mode,self.rules["nu"])

    def portfolio_gate(self,panel,i,signal):
        gains, reference, pod, dates = [], [], [], []
        previous = [None,None]
        lower = max(signal.first+self.risk_window-1,i-80)
        for t in range(lower,i-signal.horizon+1,signal.horizon):
            drift, receipt = signal.calibrated(t)
            if receipt["code"]!="RULE_ESTIMATED":
                continue
            end = t+signal.horizon
            state = self.state(panel,t,end,signal.first)
            if len(state.quotes)<5:
                continue
            seed = self.rules["seed"]+3_000_097+t
            daily = self.simulate(state.history,signal.horizon,96,seed,"multivariate_t_har")
            terminal = np.prod(1+daily,axis=1)
            field = self.threshold(terminal,seed+1)
            local = _align(drift,panel.tickers,state.quotes)
            changed = np.prod(1+np.clip(daily+local,-.95,.95),axis=1)
            plans = [select(state.quotes,marks,field,self.rules,self.budget) for marks in (terminal,changed)]
            if any(p is None for p in plans):
                continue
            path = panel.history(end,t+1).returns
            outcome = np.prod(1+_align(path,panel.tickers,state.quotes),axis=0)
            if any(not self.observed_plan(p,outcome,state.quotes) for p in plans):
                continue
            net = []
            for k,p in enumerate(plans):
                capital = float(self.rules["capital_mxn"])
                exposure = {q:float(v)/capital for q,v in p["notional"].items()}
                rev = {q.ticker:q for q in state.quotes}
                former = previous[k] or exposure
                if former.keys()-rev.keys():
                    break
                cost = sum((exposure.get(n,0)-former.get(n,0))*float(rev[n].buy_rate)
                           if exposure.get(n,0)>=former.get(n,0)
                           else (former.get(n,0)-exposure.get(n,0))*float(rev[n].sell_rate)
                           for n in exposure.keys()|former.keys())
                net.append((float(net_return(p,outcome[None,:],state.quotes,self.rules)[0])-cost,exposure))
            if len(net)!=2:
                previous = [None,None]
                continue
            previous = [n[1] for n in net]
            b,a = net[0][0],net[1][0]
            bmarks = outcome[np.isfinite(outcome)]
            q3 = self.threshold(bmarks[None,:],seed+2)[:,0]
            reference.append(b)
            gains.append(a)
            pod.append(float(np.mean((a>q3).astype(float)-(b>q3).astype(float))))
            dates.append(t)
        if len(gains)<5:
            return {"passed":False,"code":"INSUFFICIENT_INTEGER_GATE_SUPPORT","windows":len(gains)}
        stats = ml.hac(np.array(gains)-reference,dates)
        lb = stats["mean"]-norm.ppf(.95)*stats["se"]
        change = float(np.mean(pod))
        ok = bool(lb>0 and change>0)
        return {"passed":ok,"code":"ADMITTED" if ok else "NO_NET_TOURNAMENT_VALUE",
                "net_delta":stats,"net_delta_lower":float(lb),"podium_delta":change,"windows":len(gains)}

    def forecast_origin(self,panel,i,end,count,mode="multivariate_t_har",fundamental=False,first=0):
        if count<1:
            raise ValueError("INVALID_SCENARIO_COUNT")
        s = self.state(panel,i,end,first)
        gate = {"passed":False,"code":"KAPPA_ZERO","variant":"KAPPA_ZERO"}
        if len(s.quotes)<5:
            return None,gate,s
        seed = self.rules["seed"]+i*31
        try:
            daily = self.simulate(s.history,self.rules["horizon"],count,seed,mode)
        except ValueError as error:
            if str(error)!="INSUFFICIENT_CONTIGUOUS_BOOTSTRAP_SUPPORT":
                raise
            return None,gate | {"code":str(error)},s
        terminal = np.prod(1+daily,axis=1)
        field = self.threshold(terminal,seed+1)
        if fundamental:
            signal = self.signal(panel,first)
            drift, stats = signal.calibrated(i)
            gate = stats | {"passed":False,"variant":"FUNDAMENTAL_IC_SIGMA_Z"}
            if stats["code"]=="RULE_ESTIMATED":
                gate.update(self.portfolio_gate(panel,i,signal))
                if gate["passed"]:
                    local = _align(drift,panel.tickers,s.quotes)
                    gate["daily_mu_by_ticker"] = dict(zip((q.ticker for q in s.quotes),map(float,local),strict=True))
                    terminal = np.prod(1+np.clip(daily+local,-.95,.95),axis=1)
        return select(s.quotes,terminal,field,self.rules,self.budget),gate,s

    def independent_gate(self,plan,state,i,count,mode):
        if plan is None:
            codes = ["NO_FEASIBLE_PORTFOLIO"]
            if count<self.min_trials:
                codes.insert(0,"INSUFFICIENT_POWER")
            return {"passed":False,"codes":codes,"n_trials":count,"min_trials":self.min_trials}
        seed = self.rules["seed"]+1_000_003+i*31
        terminal = np.prod(1+self.simulate(state.history,self.rules["horizon"],count,seed,mode),axis=1)
        thresholds = self.threshold(terminal,seed+1)
        net = net_return(plan,terminal,state.quotes,self.rules)
        by_mix = [stop_gate(net,t,self.entrants,self.ruin,self.min_trials) for t in thresholds]
        worst = min(by_mix,key=lambda g:g["podium_hits"])
        aggregate = worst.copy()
        aggregate["codes"] = sorted({code for mix in by_mix for code in mix["codes"]})
        if aggregate["cvar95"] is not None and aggregate["cvar95"]>self.budget:
            aggregate["codes"].append("CVaR_BUDGET_EXCEEDED")
        aggregate["passed"] = not aggregate["codes"]
        aggregate["posterior"] = {"mixtures":len(by_mix),
            "podium_p_mean":float(np.mean([g["podium_hits"]/len(net) for g in by_mix])),
            "podium_p_worst":worst["podium_hits"]/len(net)}
        return aggregate

    def commitment(self,panel,i,end,count,mode="multivariate_t_har",fundamental=False,first=0):
        plan,ml_gate,state = self.forecast_origin(panel,i,end,count,mode,fundamental,first)
        stop = self.independent_gate(plan,state,i,count,mode)
        snapshot = {"quotes":[vars(q) for q in state.quotes],
                    "returns":[[float(v) if np.isfinite(v) else None for v in row] for row in state.history]}
        result = {"as_of_date":panel.dates[i],"origin":i,"protocol":self.rules,"data_kind":panel.kind,
                  "rivals":self.families,"rival_posterior":None if self.posterior is None else self.posterior.mixes.tolist(),
                  "risk_snapshot_sha256":digest(canonical(snapshot)),"scenario_count":count,"scenario_model":mode,
                  "risk_window":self.risk_window,"ml_window_kind":"SHORT_FIXTURE" if panel.kind=="SYNTHETIC_FIXTURE" else "EXPANDING_504_MIN",
                  "eligible":state.eligible,"risk_tickers":[q.ticker for q in state.quotes],
                  "insufficient_risk_support":state.unavailable_risk,"friction":state.friction,
                  "stop_gate":stop,"ml_gate":ml_gate,"manual_entry":True,"applicable_to_real_account":False,
                  "manual_proposal":plan if stop["passed"] else None}
        return result,plan,state

    @staticmethod
    def observed_plan(plan, terminal, quotes):
        return all(np.isfinite(terminal[j]) for j,q in enumerate(quotes) if q.ticker in plan["shares"])

    def defensive_net(self,weights,terminal,quotes):
        keep = weights>1e-10
        if not np.isfinite(terminal[keep]).all():
            return None
        w = weights[keep]
        buy = np.array([float(q.buy_rate) for q,k in zip(quotes,keep,strict=True) if k])
        sell = np.array([float(q.sell_rate) for q,k in zip(quotes,keep,strict=True) if k])
        return float(w@(terminal[keep]*(1-sell))/(1+w@buy)-1)

    def evaluate_path(self,panel,i,end,plan,state,qpath,ratchet,first=0):
        if ratchet!="disabled":
            for day in range(i+5,end):
                held = np.prod(1+_align(panel.history(day,i+1).returns,panel.tickers,state.quotes),axis=0)
                if not self.observed_plan(plan,held,state.quotes):
                    continue
                net = float(net_return(plan,held[None,:],state.quotes,self.rules)[0])
                action = intra_tournament(net-qpath[day-i-1],.015,0,0,1,ratchet=ratchet)
                if not action.startswith("RATCHET"):
                    continue
                if not set(plan["shares"]).issubset({q.ticker for q in panel.quotes(day,day,self.rules)}):
                    continue
                if action=="RATCHET_CASH":
                    return net,day-i
                today = self.state(panel,day,end,first)
                try:
                    weights,_ = self.defensive_weights(today.history,today.quotes)
                except ValueError as error:
                    if str(error)!="INSUFFICIENT_DEFENSIVE_UNIVERSE":
                        raise
                    continue
                remaining = np.prod(1+_align(panel.history(end,day+1).returns,panel.tickers,today.quotes),axis=0)
                after = self.defensive_net(weights,remaining,today.quotes)
                return (None if after is None else (1+net)*(1+after)-1),day-i
        terminal = np.prod(1+_align(panel.history(end,i+1).returns,panel.tickers,state.quotes),axis=0)
        if not self.observed_plan(plan,terminal,state.quotes):
            return None,None
        return float(net_return(plan,terminal[None,:],state.quotes,self.rules)[0]),None

    def run(self,returns,scenario_count=256,mode="multivariate_t_har",max_windows=4,
            clean_mask=None,kind="SYNTHETIC_FIXTURE",metadata=None,dates=None, *, cost_ledger=None):
        if isinstance(returns,PointInTimePanel):
            panel = returns
            if panel.kind!="SYNTHETIC_FIXTURE" and clean_mask is None:
                raise ValueError("REAL_WINDOW_METADATA_REQUIRED")
        else:
            if kind!="SYNTHETIC_FIXTURE":
                raise ValueError("REAL_WINDOW_METADATA_REQUIRED" if metadata is None else "POINT_IN_TIME_PANEL_REQUIRED")
            panel = FixturePanel(returns,self.fixture_catalogue,dates)
        horizon = self.rules["horizon"]
        if not 25<=horizon<=30 or max_windows<1:
            raise ValueError("INVALID_ROLLING_PANEL")
        mask = np.ones(len(panel.dates),dtype=bool) if clean_mask is None else np.array(clean_mask,dtype=bool,copy=True)
        if mask.shape!=(len(panel.dates),):
            raise ValueError("INVALID_HOLDOUT_MASK")
        if panel.dates and isinstance(panel.dates[0],str):
            mask &= np.array([not "2026-01-01"<=d<="2026-10-31" for d in panel.dates])
        # For explicitly partitioned data, use independent contiguous clean segments.
        records = []
        for i in range(self.risk_window-1,len(mask)-horizon,horizon):
            end = i+horizon
            if not mask[i+1-self.risk_window:end+1].all():
                continue
            dirty = np.flatnonzero(~mask[:i+1])
            clean_start = int(dirty[-1])+1 if len(dirty) else 0
            if clean_start and isinstance(panel,PointInTimePanel):
                # The first return needs two uncontaminated price observations.
                clean_start += 1
                if i+1-self.risk_window < clean_start:
                    continue
            candidates = [self.commitment(panel,i,end,scenario_count,mode,fundamental=flag,first=clean_start)
                          for flag in (False,True)]
            state = candidates[0][2]
            before = [r[0] for r in candidates]
            for payload in before:
                payload["forecast_sha256"] = digest(canonical(payload))
            # Use each realized vintage for the ratchet rather than the final date's survivor set.
            terminal = np.prod(1+_align(panel.history(end,i+1).returns,panel.tickers,state.quotes),axis=0)
            qpath = []
            realized_thresholds = None
            for day in range(i+1,end+1):
                observed = np.prod(1+_align(panel.history(day,i+1).returns,panel.tickers,state.quotes),axis=0)
                observed = observed[np.isfinite(observed)]
                realized_thresholds = (self.threshold(observed[None,:],self.rules["seed"]+2_000_033+i+day)[:,0]
                                       if len(observed) else None)
                qpath.append(float(realized_thresholds.mean()) if realized_thresholds is not None else np.nan)
            has_q3 = realized_thresholds is not None
            try:
                w,cert = self.defensive_weights(state.history,state.quotes)
                defense = self.defensive_net(w,terminal,state.quotes)
            except ValueError as error:
                if str(error)!="INSUFFICIENT_DEFENSIVE_UNIVERSE":
                    raise
                defense,cert = None,None
            if cost_ledger is not None:
                # Record both sides once, on the same unmodified portfolios and marks.
                trades = {}
                if defense is not None:
                    buy = np.array([float(q.buy_rate) for q in state.quotes])
                    held = np.where(w > 1e-10, w, 0.)
                    trades["defensive_15"] = _turnover(held / (1 + held @ buy), terminal, state.quotes, defense)
                for name, (_, plan, _) in zip(("kappa_zero","ml"), candidates, strict=True):
                    if plan is not None and self.observed_plan(plan,terminal,state.quotes):
                        net = float(net_return(plan,terminal[None,:],state.quotes,self.rules)[0])
                        weights = np.array([float(plan["notional"].get(q.ticker,0))/float(self.rules["capital_mxn"])
                                            for q in state.quotes])
                        trades[name] = _turnover(weights, terminal, state.quotes, net)
                cost_ledger.append({"origin":i, "strategies":trades})
            variants = []
            for tag,(payload,plan,_) in zip(("kappa_zero","ml"),candidates,strict=True):
                item = {"mode":tag,"ml_gate":payload["ml_gate"],"stop_gate":payload["stop_gate"],
                        "forecast_sha256":payload["forecast_sha256"],"net":{}}
                if plan is not None:
                    for ratchet in ("disabled","cash","min_variance"):
                        net,day = self.evaluate_path(panel,i,end,plan,state,qpath,ratchet,clean_start)
                        podium = net>realized_thresholds if net is not None and has_q3 else None
                        item["net"][ratchet] = {"return":net,"podium":None if podium is None else net>qpath[-1],
                                               "posterior_podium_mean":None if podium is None else float(podium.mean()),
                                               "posterior_podium_worst":None if podium is None else float(podium.min()),
                                               "ratchet_session":day,"state":"NO_OBSERVED_TERMINAL_MARK" if net is None else "OBSERVED"}
                variants.append(item)
            records.append({"origin":i,"outer_start":i+1,"outer_end":end,"q3":float(qpath[-1]) if has_q3 else None,
                            "eligible":state.eligible,"risk_tickers":before[0]["risk_tickers"],"kkt":cert,
                            "defensive_15_net":defense,"variants":variants})
            if len(records)>=max_windows:
                break
        return {"data_kind":panel.kind,"mode":mode,"windows":records,
                "variant_ledger":["KAPPA_ZERO","FUNDAMENTAL_IC_SIGMA_Z"],
                "status":"OK" if records else "INSUFFICIENT_CLEAN_WINDOWS"}


def _matrix(returns,quotes):
    from .panel import History
    return History(np.asarray(returns),tuple(q.ticker for q in quotes))


def _align(returns,tickers,quotes):
    idx = {t:i for i,t in enumerate(tickers)}
    return np.asarray(returns)[...,[idx[q.ticker] for q in quotes]]

def _turnover(weights, terminal, quotes, net):
    amounts = {"Local":0., "SIC":0.}
    for w, ending, q in zip(weights, terminal, quotes, strict=True):
        if w:
            amounts[q.bucket] += float(w * (1 + ending))
    return {"floor_return":net, "two_sided_turnover_per_capital":amounts}


def cost_sensitivity(ledger, bucket_evidence):
    """Reprice fixed buy/sell notionals; compare aggregate returns on common windows."""
    from itertools import combinations, product
    buckets = ("Local","SIC")
    levels = ("floor","p50","p75","p90")
    spreads = {b: {"floor":bucket_evidence[b]["provisional_floor_full_spread_bps"],
                   **{k:bucket_evidence[b]["spread_quantiles_bps"][k] for k in levels[1:]}}
               for b in buckets}
    if not all(np.isfinite(v) and v >= 0 for grid in spreads.values() for v in grid.values()):
        raise ValueError("UNAVAILABLE_COST_GRID")
    names = ("defensive_15","kappa_zero","ml")
    common = [window["strategies"] for window in ledger if set(names) <= window["strategies"].keys()]
    scenarios = []
    base = None
    for pair in product(levels, repeat=len(buckets)):
        chosen = dict(zip(buckets, pair, strict=True))
        returns = {}
        for name in names:
            values = []
            for window in common:
                trade = window[name]
                difference = sum(trade["two_sided_turnover_per_capital"][b]
                                 * (spreads[b][chosen[b]] - spreads[b]["floor"]) / 20_000 for b in buckets)
                values.append(trade["floor_return"] - difference)
            returns[name] = float(np.mean(values)) if values else None
        order = {f"{a}/{b}":int(np.sign(returns[a]-returns[b])) for a,b in combinations(names,2)} if common else {}
        if base is None:
            base = order
        scenarios.append({"full_spread_levels":chosen, "mean_net_returns":returns,
                          "order_preserved":order == base if common else None,
                          "pairwise_order":order})
    return {"basis":"FIXED_NOTIONAL_DISABLED_RATCHET", "windows_supplied":len(ledger),
            "common_windows":len(common), "full_spread_bps":spreads, "scenarios":scenarios}
