import json
import os
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest

from reto_quant_v2.backtest import RollingTournamentBacktester
from reto_quant_v2.configuration import config
from reto_quant_v2.data import CorporateAction, sha
from reto_quant_v2.fixtures import catalogue, snapshot
from reto_quant_v2.friction_ml import FrictionModel
from reto_quant_v2.fundamental import FundamentalSignal, fundamental_mean, shrink_ic
from reto_quant_v2.optimizer import net_return, stop_gate
from reto_quant_v2.panel import PointInTimePanel
from reto_quant_v2.risk import fit_future, har_variance
from reto_quant_v2.rivals import abc_update, q3
from reto_quant_v2.rivals_posterior import posterior_q3
from reto_quant_v2.shadow import canonical
from reto_quant_v2.spreads import _v1_descriptive_estimator, abdi_ranaldo, corwin_schultz, spread_estimator


def clock(date,hour="15:00"):
    return date+"T"+hour+":00-06:00"


@pytest.fixture(scope="module")
def rolling_inputs():
    days = pd.bdate_range("2020-01-02",periods=111).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(943)
    prices = np.arange(30,62)*np.exp(np.cumsum(rng.normal(.0002,.005,(len(days),32)),axis=0))
    names = [f"S{i:02}" for i in range(prices.shape[1])]
    declarations = [
        (name,name,"EQUITY",days[75] if j==31 else days[0],None,clock(days[75] if j==31 else days[0],"09:00"))
        for j,name in enumerate(names)
    ]
    # The delist becomes known at the last usable date. Before then the
    # previously published open interval remains admissible.
    declarations.append((names[0],names[0],"EQUITY",days[0],days[70],clock(days[70],"09:00")))
    universe = pd.DataFrame(declarations,columns="ticker issuer instrument_type valid_from valid_through known_at".split())
    bars = []
    for i,day in enumerate(days):
        for j,name in enumerate(names):
            if (j==0 and i>70) or (j==31 and i<75):
                continue
            p = prices[i,j]
            bars.append((day,name,"Local","MXN",p,p*1.005,p*.995,p,100_000,
                         p-.01,p+.01,100_000,100_000,clock(day,"14:55"),clock(day,"14:54")))
    bars = pd.DataFrame(bars,columns="date ticker market_bucket currency open high low close volume bid ask bid_qty ask_qty available_at quote_timestamp".split())
    return days,names,bars,universe


def build_panel(source,mutate=False):
    days,names,bars,universe = source
    actions = []
    if mutate:
        bars = bars.copy()
        future = bars.date>days[59]
        bars.loc[future,["open","high","low","close","bid","ask"]] *= 20
        bars.loc[future,"ask_qty"] = 0
        x = universe.iloc[-2].copy()
        x[["ticker","issuer"]] = "AA_FUTURE"
        universe = pd.concat([universe,x.to_frame().T],ignore_index=True)
        new_bar = bars.loc[bars.date.eq(days[75])].iloc[0].copy()
        new_bar.ticker = "AA_FUTURE"
        bars = pd.concat([bars,new_bar.to_frame().T],ignore_index=True)
        actions = [CorporateAction("S01","EARNINGS",days[65],clock(days[60],"10:00")),
                   CorporateAction("S02","SPLIT",days[74],clock(days[65],"10:00"),2.)]
    rates = pd.DataFrame(columns=["date","available_at","usd_mxn"])
    return PointInTimePanel(bars,universe,rates,actions,days,[clock(d) for d in days],
                            core_tickers=set(names[:7]),kind="SYNTHETIC_FIXTURE")


@pytest.fixture(scope="module")
def backtester():
    rules = config("tournament") | {"risk_window":60,"min_trials":16,"friction_min_samples":10_000}
    return RollingTournamentBacktester(rules,config("rivals"),entrants=40)


def test_origin_features_weights_orders_commit_ignore_appended_and_altered_future(rolling_inputs,backtester):
    base,changed = [build_panel(rolling_inputs,v) for v in (False,True)]
    i = 59
    pred = [FundamentalSignal(p,60).origin(i) for p in (base,changed)]
    assert pred[0] is not None and pred[1] is not None
    for field in ("features","scale"):
        x = getattr(pred[0],field)
        y = getattr(pred[1],field)[[changed.tickers.index(t) for t in base.tickers]]
        assert x.tobytes() == y.tobytes()
    commits = [backtester.commitment(p,i,84,32,"multivariate_normal",fundamental=True)
               for p in (base,changed)]
    assert canonical(commits[0][0]) == canonical(commits[1][0])
    assert commits[0][1] and commits[1][1]
    for field in ("shares","weights"):
        assert canonical(commits[0][1][field]) == canonical(commits[1][1][field])
    for panel,(_,_,state) in zip((base,changed),commits,strict=True):
        assert "AA_FUTURE" not in state.eligible


def test_delisting_sparse_lifecycle_and_adjacent_returns(rolling_inputs,backtester):
    panel = build_panel(rolling_inputs)
    for i,expected in [(59,True),(70,True),(71,False),(84,False)]:
        assert ("S00" in {q.ticker for q in panel.quotes(i,i,backtester.rules)}) == expected
    window = panel.history(86,55).returns
    n = panel.tickers.index("S00")
    assert np.isfinite(window[:16,n]).all() and np.isnan(window[16:,n]).all()
    ipo = panel.tickers.index("S31")
    assert np.isnan(window[:21,ipo]).all() and np.isfinite(window[21:,ipo]).all()
    result = backtester.run(panel,scenario_count=16,max_windows=2,mode="multivariate_normal")
    a,b = result["windows"]
    assert a["origin"]==59 and b["origin"]==84
    assert "S00" in a["eligible"] and "S00" not in b["eligible"]
    assert "S31" not in a["eligible"] and "S31" in b["eligible"]
    assert "S31" not in b["risk_tickers"]
    assert np.isfinite(net_return({"notional":{"S01":500},"cash_mxn":999_500},
                       [[np.nan,1.01]],panel.quotes(59,59,backtester.rules)[:2],backtester.rules)).all()


def test_sparse_panel_splits_and_fx_use_only_known_vintages(backtester):
    days = ["2020-01-02","2020-01-03","2020-01-06","2020-01-07"]
    bars = pd.DataFrame(
        [(d,t,b,c,v,v,v,v,1000,v-.01,v+.01,120,100,clock(d,"14:55"),clock(d,"14:54"))
         for t,b,c,marks in [("SPLIT","Local","MXN",[99,101,50,51]),("SIC","SIC","USD",[10,10,10,10])]
         for d,v in zip(days,marks,strict=True)],
        columns="date ticker market_bucket currency open high low close volume bid ask bid_qty ask_qty available_at quote_timestamp".split())
    universe = pd.DataFrame([(t,t,"EQUITY",days[0],clock(days[0],"09:00")) for t in ("SIC","SPLIT")],
                            columns="ticker issuer instrument_type valid_from known_at".split())
    rates = pd.DataFrame([(d,v,clock(d,"15:01" if j==2 else "14:00"))
                          for j,(d,v) in enumerate(zip(days,[18.5,19.5,20.5,21.5],strict=True))],
                         columns="date usd_mxn available_at".split())
    split = CorporateAction("SPLIT","SPLIT",days[2],clock(days[3],"09:00"),2)
    panel = PointInTimePanel(bars,universe,rates,[split],days,[clock(d) for d in days],kind="SYNTHETIC_FIXTURE")
    origin = panel.history(2).returns
    later = panel.history(3).returns
    assert origin[-1,1]==pytest.approx(50/101-1)
    assert later[2,1]==pytest.approx(50/50.5-1)
    assert np.isnan(origin[-1,0]) and later[2,0]==pytest.approx(205/195-1)
    assert {q.ticker for q in panel.quotes(2,2,backtester.rules)}=={"SPLIT"}
    assert {q.ticker:float(q.price_mxn) for q in panel.quotes(3,3,backtester.rules)}=={"SPLIT":51.,"SIC":215.}


def test_inactive_risk_and_clean_expanding_windows(rolling_inputs,backtester):
    panel = build_panel(rolling_inputs)
    early = backtester.state(panel,84,109)
    assert "S31" in early.unavailable_risk and early.history.shape[0]==60
    sig = FundamentalSignal(panel,504,first=20)
    mu,receipt = sig.calibrated(109)
    assert receipt["code"]=="INSUFFICIENT_ML_HISTORY" and receipt["available_sessions"]==90
    assert not mu.any()
    assert sig.origin(38) is None and sig.origin(39) is not None


def test_purged_ic_uses_minimum_expanding_training_and_known_targets(monkeypatch):
    from reto_quant_v2 import ml
    from types import SimpleNamespace

    size = 32
    signal = FundamentalSignal(SimpleNamespace(tickers=tuple(range(size))),504)
    z = np.linspace(-1,1,size)
    sigma = np.linspace(.01,.02,size)
    examined = []
    def maturity(i):
        return ml.Sample(i,i+5,z[:,None],z,sigma*np.sqrt(5))
    def predict(model,training,row):
        assert model=="ridge_interactions_huber"
        assert min(s.origin for s in training)==19
        assert max(s.maturity for s in training)<=row.origin-20
        assert max(s.origin for s in training)>=503
        examined.append(row.origin)
        return z*row.scale

    monkeypatch.setattr(signal,"origin",maturity)
    monkeypatch.setattr(signal,"matured",maturity)
    monkeypatch.setattr(ml,"predict",predict)
    assert signal.prediction(527) is None and not examined
    mu,info = signal.calibrated(590)
    dates = info["oos_origins"]
    assert dates and max(dates)<=585 and all(t in examined for t in dates)
    assert info["code"]=="RULE_ESTIMATED"
    ic = len(dates)/(len(dates)+20)
    np.testing.assert_allclose(mu, ic*sigma*z/z.std(),atol=1e-16)


def test_predicted_friction_filters_candidates_before_scenarios(rolling_inputs,backtester,monkeypatch):
    def predict(model,origin,tickers):
        assert "S01" in tickers
        return {"state":"PREDICTED","probabilities":{"S01":.99,"S02":.01}}

    monkeypatch.setattr(FrictionModel,"predict",predict)
    panel = build_panel(rolling_inputs)
    result, plan, state = backtester.commitment(panel,59,84,16,"multivariate_normal")
    assert plan is not None and "S01" not in plan["shares"]
    assert "S01" in state.eligible and "S01" not in result["risk_tickers"]
    assert "S02" in result["risk_tickers"] and result["friction"]["excluded"]==["S01"]


def test_independent_processes_and_prefix_seal(tmp_path):
    run = lambda *a:subprocess.run(
        [sys.executable,"-B","-m","reto_quant_v2.cli",*map(str,a)],capture_output=True,check=False,
        env=os.environ | {"OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"2","PYTHONHASHSEED":"random"})
    f, f2 = tmp_path/"fixture.json",tmp_path/"changed.json"
    assert run("make-fixture","--out",f).returncode==0
    doc = json.loads(f.read_bytes())
    as_of = doc["dates"][139]
    longer = snapshot(251)
    assert doc["returns"][:140]==longer["returns"][:140]
    longer["returns"][140]=["future payload intentionally excluded"]
    f2.write_bytes(canonical(longer))
    a,b = (tmp_path/n for n in ("a","b"))
    p,q = (run("shadow-run","--input",x,"--as-of",as_of,"--out",y,"--scenarios",48)
           for x,y in ((f,a),(f2,b)))
    assert p.returncode==q.returncode==2 and p.stdout==q.stdout and not p.stderr and not q.stderr
    for name in ("forecast_commit.json","holdout_journal.jsonl"):
        assert (a/name).read_bytes()==(b/name).read_bytes() and sha(a/name)==sha(b/name)
    assert "INSUFFICIENT_POWER" in json.loads(p.stdout)["stop_codes"]


def test_risk_models_preserve_calendar_gaps():
    sample = np.linspace(.001,.02,60)[:,None]
    sample[2::3] = np.nan
    assert har_variance(sample)[0]==pytest.approx(np.nanmean(sample**2))
    assert np.isfinite(fit_future(sample,25,8,1,"multivariate_t_har")).all()
    with pytest.raises(ValueError,match="INSUFFICIENT_CONTIGUOUS_BOOTSTRAP_SUPPORT"):
        fit_future(sample,25,8,1,"block_bootstrap")


def test_power_is_not_the_wilson_rejection():
    weak = stop_gate(np.zeros(7),np.ones(7),100,.01,min_trials=8)
    supported = stop_gate(np.zeros(8),np.ones(8),100,.01,min_trials=8)
    assert weak["codes"]==["INSUFFICIENT_POWER"] and weak["wilson_low"] is None
    assert supported["codes"]==["WILSON_NOT_ABOVE_RANDOM"] and supported["wilson_low"]==0.


def test_defensive_requires_fill_and_strict_sic_spread_limit(backtester):
    q = list(catalogue(9,backtester.rules))
    q[0] = replace(q[0],executable=False)
    q[6] = replace(q[6],spread_bps=25.)
    q[7] = replace(q[7],spread_bps=24.999)
    rng = np.random.default_rng(512)
    x = rng.normal(0,.01,(60,len(q)))
    x[:,[0,6,7]] *= .2
    w,cert = backtester.defensive_weights(x,q)
    assert w[0]==w[6]==0. and w[7]>0. and cert["kkt_map"]<=1e-8


def test_fundamental_rule_and_shrinkage():
    ic = shrink_ic([.25,.5,.75],strength=3)
    assert ic==.25 and shrink_ic([-.2,-.8],strength=3)==0.
    np.testing.assert_array_equal(fundamental_mean(ic,[.01,.02,.04],[-1.,0.,1.]),[-.0025,0.,.01])


class LaggedQuotes:
    def __init__(self,changed_after=None):
        self.changed_after = changed_after

    def friction_at(self, i):
        d = {}
        for j in range(12):
            latent = (i+j)//10%2
            op = 80+j
            bad = ((i+j-1)//10)%2==1
            spread = 80 if bad else 2
            flag = "MISSING_SIDE_NO_FILL" if bad and j%2 else "ADMITTED"
            if self.changed_after is not None and i>=self.changed_after:
                latent,spread,flag = 3,100,"MISSING_SIDE_NO_FILL"
            d[str(j)] = (op,op*(1+.002+latent*.015),op*.998,op*(1+latent*.014),
                          9000/(1+latent),flag,spread)
        return d


def test_friction_is_lagged_and_calibrated_out_of_sample():
    a,b = FrictionModel(LaggedQuotes(),mode="logistic_l2"),FrictionModel(LaggedQuotes(50),mode="logistic_l2")
    assert a.predict(50)==b.predict(50) and a.labels(50)!=b.labels(50)
    scores = a.evaluate(range(50,65))
    assert scores["matches"]==15*12
    assert scores["brier"]<.25 and scores["log_loss"]<np.log(2)


def test_abc_conditioning_is_reproducible_and_keeps_family_parameters():
    families = config("rivals")
    fields = [{"market_factor":m,"returns":(m + np.linspace(-.1,.1,80)).tolist()} for m in (-.04,0,.05)]
    with pytest.raises(ValueError,match="INSUFFICIENT_CONDITIONED_RIVAL_FIELDS"):
        abc_update(fields[:1],families,[1]*len(families),123)
    before = canonical(families)
    a,b = [abc_update(fields,families,[1]*len(families),123,draws=30,keep=5) for _ in range(2)]
    assert a.mixes.tobytes()==b.mixes.tobytes() and a.distances.tobytes()==b.distances.tobytes()
    np.testing.assert_allclose(a.mixes.sum(axis=1),1.)
    thresholds = posterior_q3(np.array([-.05,.01,.05]),80,families,a,112,4)
    assert thresholds.shape==(5,3) and canonical(families)==before
    for mix,out in zip(a.mixes,thresholds,strict=True):
        expected = q3(np.array([-.05,.01,.05]),80,[dict(f,mass=m) for f,m in zip(families,mix,strict=True)],112,4)
        np.testing.assert_array_equal(out,expected)


def test_ohlc_estimators_gap_and_local_calibration():
    h,l,c = np.exp([.06]*3),np.exp([0.]*3),np.exp([.05]*3)
    np.testing.assert_allclose(corwin_schultz(h,l),2*np.tanh(.03))
    assert abdi_ranaldo(h,l,c)==pytest.approx(.04)
    assert np.isnan(corwin_schultz([2,np.nan,2],[1,1,1])).all()
    calendar = pd.bdate_range("2020-04-01",periods=5).strftime("%Y-%m-%d")
    f = pd.DataFrame(
        [(d,t,k,cc,11.,9.,10.5) for d in calendar for t,k,cc in [("LOCAL","Local","MXN"),("SIC","SIC","USD")]],
        columns="date ticker market_bucket currency high low close".split())
    observed = pd.DataFrame(
        [(d,"LOCAL","Local","MXN",10.,10.05) for d in calendar],
        columns="date ticker market_bucket currency bid ask".split())
    gaps = f.loc[~(f.ticker.eq("SIC") & f.date.eq(calendar[2]))]
    result = _v1_descriptive_estimator(gaps,observed,sessions=calendar,ar_window=2)
    loc = [r for r in result if r["bucket"]=="Local"]
    assert all(r["mid_bps"]==pytest.approx(49.87531172) for r in loc)
    sic = [r for r in result if r["bucket"]=="SIC"]
    assert sic[0]["proxy_count"]==2 and sic[1]["proxy_count"]==0
    assert all(r["warnings"]==["PRIMARY_USD_WITHOUT_OBSERVED_SIC_PREMIUM"] for r in sic)


@pytest.fixture
def provider_input(tmp_path):
    days = ["2020-01-02","2020-01-03","2020-01-06","2020-01-07"]
    specs = {"SIC":("SIC","USD",[50,26,27,28]),"LOC":("Local","MXN",[31,32,33,34]),
             "DELIST":("Local","MXN",[71,72,73])}
    raw = [(d,t,b,cur,p,d+"T16:00:00-05:00" if cur=="USD" else None)
           for t,(b,cur,pieces) in specs.items() for d,p in zip(days,pieces)]
    close = [(d,t,p*20 if cur=="USD" else p) for d,t,b,cur,p,_ in raw]
    records = {
        "prices":("date ticker market_bucket currency close primary_close_timestamp",raw),
        "adjusted":("date ticker adjusted_close",[(d,t,p/2 if t=="SIC" and d==days[0] else p) for d,t,_,_,p,_ in raw]),
        "actions":("ticker kind effective_date known_at confirmed ratio",[("SIC","SPLIT",days[1],clock(days[0]),True,2)]),
        "fx":("date usd_mxn fix_timestamp available_at",[(d,20,clock(d,"12:00"),clock(d,"12:30")) for d in days]),
        "universe":("ticker valid_from valid_through",[(t,days[0],None if t!="DELIST" else days[2]) for t in specs]),
        "reference":("date ticker close_mxn",close),
        "calendar":("date",[(d,) for d in days]),
    }
    inputs = {k:tmp_path/(k+".csv") for k in records}
    for k,(columns,rows) in records.items():
        pd.DataFrame(rows,columns=columns.split()).to_csv(inputs[k],index=False)
    inputs["terms"] = tmp_path/"terms.txt"
    inputs["terms"].write_text("Synthetic terms fixture for hash verification.",encoding="utf-8")
    return tmp_path,inputs


@pytest.mark.parametrize("failure,code", [
    (None,None),("legacy_format",None),("missing_terms","TERMS_EVIDENCE_NOT_VERIFIED"),("wrong_hash","TERMS_EVIDENCE_NOT_VERIFIED"),
    ("bad_split","SPLITS_NOT_VALIDATED"),("drop_delist","NO_VERIFIED_INACTIVE_TICKER"),
    ("ref_conflict","REFERENCE_OVERLAP_REJECTED"),("missing_fx","INSUFFICIENT_FIX_TIMING_EVIDENCE")])
def test_provider_acceptance_cli(provider_input,failure,code):
    from reto_quant_v2.cli import main
    tmp,inputs = provider_input
    terms_hash = sha(inputs["terms"])
    if failure=="legacy_format":
        frame = pd.read_csv(inputs["reference"])
        frame["fecha"] = pd.to_datetime(frame.date).dt.strftime("%d/%m/%Y")
        frame.rename(columns={"ticker":"emisora","close_mxn":"precio"}).assign(serie="")[
            ["emisora","serie","fecha","precio"]].to_csv(inputs["reference"],index=False)
    elif failure=="missing_terms":
        inputs["terms"].unlink()
    elif failure=="wrong_hash":
        terms_hash = "0"*64
    elif failure=="bad_split":
        inputs["actions"].write_text(inputs["actions"].read_text().replace(",2\n",",3\n"))
    elif failure=="drop_delist":
        for key in ("prices","adjusted"):
            f = pd.read_csv(inputs[key])
            f.loc[~f.ticker.eq("DELIST")].to_csv(inputs[key],index=False)
    elif failure=="ref_conflict":
        with inputs["reference"].open("a") as f:
            f.write("2020-01-02,SIC,960\n")
    elif failure=="missing_fx":
        f = pd.read_csv(inputs["fx"])
        f.iloc[1:].to_csv(inputs["fx"],index=False)
    out = tmp/"audit.json"
    before = {k:sha(p) for k,p in inputs.items() if p.is_file()}
    options = ["provider-acceptance","--out",str(out),"--terms-sha256",terms_hash,
               "--minimum-active","2","--minimum-overlap","3"]
    for k,p in inputs.items():
        options += ["--"+k,str(p)]
    assert main(options)==(0 if code is None else 2)
    doc = json.loads(out.read_bytes())
    assert not doc["authorized_to_fit"] and {k:sha(inputs[k]) for k in before}==before
    if code is None:
        assert doc["status"]=="PASS" and doc["codes"]==[]
        assert doc["coverage"]["counts_passing"]=={"ACTIVE":2,"INACTIVE":1}
        assert doc["confirmed_splits"][0]["reproduced_ratio"]=="2"
        assert doc["sic_fix_timing"]["rows"][0]["close_minus_fix_minutes"]==180
        assert doc["sic_fix_timing"]["rows"][0]["close_minus_fix_publication_minutes"]==150
        assert doc["sha256"]==before
    else:
        assert doc["status"]=="FAIL" and code in doc["codes"]


def _accept_probe(paths, **options):
    from reto_quant_v2.provider_acceptance import provider_acceptance
    return provider_acceptance(paths,sha(paths["terms"]),minimum_active=2,minimum_overlap=3,**options)


def test_market_calendar_keeps_95_percent_and_separates_holidays(provider_input):
    _,inputs = provider_input
    days = pd.read_csv(inputs["calendar"]).date.tolist()
    holiday = days[2]
    sessions = [(d,"BMV") for d in days]+[(d,"NYSE") for d in days if d!=holiday]+[(d,"FIX") for d in days]
    pd.DataFrame(sessions,columns=["date","market"]).to_csv(inputs["calendar"],index=False)
    for key in ("prices","adjusted"):
        frame = pd.read_csv(inputs[key])
        frame.loc[~(frame.date.eq(holiday) & frame.ticker.eq("SIC"))].to_csv(inputs[key],index=False)
    report = _accept_probe(inputs)
    assert report["status"]=="PASS", report["codes"]
    assert report["coverage"]["market_calendar_verified"]
    assert report["coverage"]["sessions_by_market"]=={"BMV":4,"NYSE":3}
    assert report["thresholds"]["minimum_coverage"]==.95
    instrument = next(x for x in report["reference_overlap"]["instruments"] if x["ticker"]=="SIC")
    assert instrument["reference_days_excluded_by_market_calendar"]==[holiday]
    assert not instrument["missing_provider_dates"]
    refused = _accept_probe(inputs,minimum_coverage=.90)
    assert refused["codes"]==["INVALID_PROVIDER_INPUT:MARKET_CALENDAR_COVERAGE_BELOW_95_PERCENT"]
    # Restore the date in NYSE without giving the provider a bar.
    pd.DataFrame(sessions+[(holiday,"NYSE")],columns=["date","market"]).to_csv(inputs["calendar"],index=False)
    report = _accept_probe(inputs)
    assert "INSUFFICIENT_LISTING_COVERAGE" in report["codes"]
    assert any(row["ticker"]=="SIC" and row["missing_dates"]==[holiday] for row in report["coverage"]["instruments"])


def test_market_calendar_declared_fix_cannot_hide_missing_rate(provider_input):
    _,inputs = provider_input
    days = pd.read_csv(inputs["calendar"]).date.tolist()
    pd.DataFrame([(d,m) for d in days for m in ("BMV","NYSE","FIX")],
                 columns=["date","market"]).to_csv(inputs["calendar"],index=False)
    fx = pd.read_csv(inputs["fx"])
    fx.iloc[1:].to_csv(inputs["fx"],index=False)
    report = _accept_probe(inputs)
    assert report["coverage"]["nyse_bmv_sessions_without_archived_fix"]==days[:1]
    assert report["coverage"]["sessions_by_market"]["NYSE"]==4
    assert "INSUFFICIENT_FIX_TIMING_EVIDENCE" in report["codes"]


def test_reference_selects_explicit_source_independently_of_order(provider_input):
    _,inputs = provider_input
    f = pd.read_csv(inputs["reference"])
    f["source"] = np.where(f.ticker.eq("SIC"),"PRIMARY_USD_X_FIX","BMV_MXN")
    alternate = f.loc[f.ticker.eq("SIC")].assign(source="SIC_MXN",close_mxn=lambda x:x.close_mxn+7)
    mixed = pd.concat([alternate,f],ignore_index=True)
    reports = []
    for data in (mixed,mixed.iloc[::-1]):
        data.to_csv(inputs["reference"],index=False)
        result = _accept_probe(inputs)
        assert result["status"]=="PASS", result["codes"]
        reports.append(result["reference_overlap"])
    assert reports[0]==reports[1]
    descriptor = next(x for x in reports[0]["instruments"] if x["ticker"]=="SIC")
    assert descriptor["chosen_reference_source"]=="PRIMARY_USD_X_FIX" and descriptor["mae_mxn"]==0


def test_reference_reports_values_per_unresolved_key_without_arbitration(provider_input):
    _,inputs = provider_input
    with inputs["reference"].open("a",encoding="utf-8") as f:
        f.write("2020-01-02,SIC,960\n")
    result = _accept_probe(inputs)
    conflicts = result["reference_overlap"]["conflicting_reference_keys"]
    assert conflicts==[{"date":"2020-01-02","ticker":"SIC","source":"UNATTRIBUTED","closes_mxn":[960.,1000.]}]
    assert "REFERENCE_OVERLAP_REJECTED" in result["codes"]


def test_local_raw_precision_uses_decimal_scale_and_keeps_original_lexeme(provider_input):
    _,inputs = provider_input
    prices = pd.read_csv(inputs["prices"],dtype={"close":"string"})
    prices.loc[prices.ticker.eq("LOC"),"close"] = ["31.0000","32.50","33.0001","34"]
    prices.to_csv(inputs["prices"],index=False)
    doc = _accept_probe(inputs)
    assert doc["status"]=="PASS"
    flag, = doc["raw_close_precision"]["rows"]
    assert flag=={"date":"2020-01-06","ticker":"LOC","close":"33.0001","decimal_places":4,"source":"UNATTRIBUTED"}


def test_declared_adjusted_tick_prices_the_rounding_error_without_global_relaxation():
    from reto_quant_v2.provider_acceptance import split_price_comparison
    tol,bound = D("1e-8"),D(".0001")
    values = ("809.13","101.02","100.9036","100.7826",D(8),tol)
    strict = split_price_comparison(*values)
    quantized = split_price_comparison(*values,bound)
    assert strict["code"]=="RATIO_MISMATCH"
    assert quantized["code"]=="MATCH_WITH_PRICE_QUANTIZATION"
    assert D(quantized["relative_error"])==D(strict["relative_error"])
    assert D(quantized["ratio_rounding_interval"][0])<8<D(quantized["ratio_rounding_interval"][1])
    wrong = split_price_comparison(*values[:3],"100.7816",D(8),tol,bound)
    assert not wrong["passed"]
    # The very same tick produces a wider relative band near five pesos.
    low = split_price_comparison(10,5,5,5,D(2),tol,bound)
    assert D(low["ratio_rounding_interval"][1])/2-1>D("1e-5")

