from decimal import Decimal as D
import numpy as np
import pytest

from reto_quant_v2.configuration import config,profile
from reto_quant_v2.fixtures import catalogue,synthetic
from reto_quant_v2.optimizer import intra_tournament,net_return,plans,quote,stop_gate,wilson
from reto_quant_v2.risk import METHODS,covariance,cvar95,fit_future,min_variance,psd,qlike


@pytest.mark.parametrize("name",METHODS)
def test_covariances_psd(name):
    r=synthetic(45,6)
    s=covariance(r,name)
    np.testing.assert_array_equal(s,psd(s))
    assert np.isfinite(qlike(np.diag(s),r[-1]**2)).all()


def test_active_group_qp_and_infeasible():
    s=np.diag([1.,1.,4.,4.])
    w,k=min_variance(s,upper=.6,groups=[(0,1)],group_caps=[.35])
    np.testing.assert_allclose(w,[.175,.175,.325,.325],atol=1e-10)
    assert k["primal"]<=1e-10 and k["kkt_map"]<=1e-8
    with pytest.raises(ValueError,match="INFEASIBLE_DOMAIN"):
        min_variance(s,upper=.1)
    with pytest.raises(ValueError,match="NON_PSD_COVARIANCE"):
        min_variance(np.diag([1.,-1.]))


def test_singular_qp():
    w,k=min_variance(np.ones((4,4)))
    assert np.isclose(w.sum(),1) and np.all(w<=.5+1e-10) and k["kkt_map"]<=1e-8


def test_student_has_heavier_far_tail_with_covariance_matched():
    r=synthetic(120,4)
    normal=fit_future(r,1,12000,71,"multivariate_normal")[:,0,0]
    t=fit_future(r,1,12000,71,"multivariate_t_har")[:,0,0]
    a,b=np.abs(normal-normal.mean()),np.abs(t-t.mean())
    assert np.quantile(b,.995)>1.12*np.quantile(a,.995)
    assert np.std(t)==pytest.approx(np.std(normal),rel=.15)


def test_joint_block_bootstrap():
    x=np.column_stack((np.arange(40),np.arange(40)*2))/1000
    samples=fit_future(x,7,15,10,"block_bootstrap",block=3)
    assert np.all(samples[:,:,1]==2*samples[:,:,0])
    np.testing.assert_allclose(np.diff(samples[:,:3,0]),.001)
    np.testing.assert_allclose(np.diff(samples[:,3:6,0]),.001)


def test_cvar_fractional_boundary():
    assert cvar95(-np.arange(25))==pytest.approx((24+.25*23)/1.25)


def test_every_integer_plan_is_costed_and_feasible():
    rules=config("tournament")
    qs=catalogue(32,rules)
    ps=list(plans(qs,rules))
    assert ps and any(len(r["core"])==2 for r in ps) and any(len(r["core"])==3 for r in ps)
    lookup={q.ticker:q for q in qs}
    for p in ps:
        assert len(set(lookup[t].issuer for t in p["shares"]))>=5
        assert len(p["satellites"])==3 and all(p["shares"][t]==1 for t in p["satellites"])
        assert sum(p["notional"][t] for t in p["core"])>=D("980000")
        assert all(0<n<=D("500000") for n in p["notional"].values())
        assert 0<=p["cash_mxn"]<=D("20000")
        assert sum(p["notional"].values())+p["entry_cost_mxn"]+p["cash_mxn"]==D("1000000")
        assert net_return(p,np.ones((1,len(qs))),qs,rules)[0]<0


def test_spread_and_execution_gate():
    rules=config("tournament")
    q=quote("FOO","X","SIC",80,rules,79,81,1000,1000,observed=True)
    bad=quote("BAD","Y","SIC",80,rules,82,81,1000,1000)
    p=list(plans(catalogue(32,rules)+[q,bad],rules))
    assert q.spread_bps==250 and q.buy_rate>D(".01") and not bad.executable
    assert all(not {"FOO","BAD"}&set(x["shares"]) for x in p)


def test_wilson_and_ruin_are_hard_stops():
    gate=stop_gate(np.zeros(200),np.ones(200),500,.015)
    assert gate["codes"]==["WILSON_NOT_ABOVE_RANDOM"] and not gate["passed"]
    gate=stop_gate(np.r_[[-.11]*20,[.15]*180],np.zeros(200),500,.015)
    assert gate["codes"]==["RUIN_LIMIT_EXCEEDED"] and gate["ruin"]==.10
    assert stop_gate(np.ones(200)*.08,np.zeros(200),500,.015)["passed"]
    assert wilson(0,200)==0


def test_policy_profiles_and_turnover_hurdle():
    rules=config("tournament")
    assert profile(rules,"competitivo_concentrado",.11)==(.11,.035)
    with pytest.raises(ValueError,match="INVALID_RISK_BUDGET"):
        profile(rules,"codo_eficiente",.10)
    assert intra_tournament(.01,.02,.005,8000,1e6)=="HOLD"
    assert intra_tournament(.03,.02,0,8000,1e6,ratchet="min_variance")=="RATCHET_MIN_VARIANCE"
