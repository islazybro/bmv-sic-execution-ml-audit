from decimal import Decimal as D
import json
import numpy as np
import pytest
from reto_quant_v2 import ml
from reto_quant_v2.backtest import RollingTournamentBacktester
from reto_quant_v2.cli import main
from reto_quant_v2.configuration import config
from reto_quant_v2.data import sha
from reto_quant_v2.fixtures import catalogue,synthetic
from reto_quant_v2.shadow import HoldoutJournal


def test_feature_mutation_and_purge():
    r=synthetic()
    change=r.copy()
    change[101:]=.99
    x,s=ml.features_at(r,100)
    y,t=ml.features_at(change,100)
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(s,t)
    a=ml.samples(r,100)
    assert all(row.maturity<=100 for row in a)
    assert all(row.maturity<=80 for row in ml.purged(a,100))
    assert ml.rank_gauss(np.ones((29,5))) is None


@pytest.mark.parametrize("name",ml.MODELS)
def test_registered_model_ladder(name):
    p=ml.samples(synthetic(),115)
    pred=ml.predict(name,ml.purged(p,109),p[-2])
    assert pred.shape==(32,) and np.isfinite(pred).all()
    if name=="zero":
        assert (pred==0).all()


def test_metrics_and_clark_west():
    y=[np.array([-.2,.1,.2]) for _ in range(12)]
    p=[a*.9 for a in y]
    zeros=[a*0 for a in y]
    result=ml.metrics(p,zeros,y,[np.ones(3)]*12,list(range(1,13)),nested=True)
    assert result["huber_delta_d2"]["mean"]<0
    assert result["spearman"]==1 and result["fama_macbeth"]["mean"]>0
    assert result["clark_west"]["mean"]>0


def test_net_gate_null_costly_and_positive_control():
    n=60
    base=np.tile([.5,.5],(n,1))
    switch=np.column_stack((np.arange(n)%2,np.arange(n)%2==0)).astype(float)
    fee=np.array([.00159223,.00962876])
    costs=ml.net_gate(np.zeros_like(base),switch,base,fee,np.full(n,.0001),np.arange(n))
    assert costs["net_delta"]["mean"]<0 and not costs["passed"]
    y=np.where(switch.astype(bool),.08,-.03)
    positive=ml.net_gate(y,switch,base,fee,np.full(n,.03),np.arange(n))
    assert positive["passed"] and positive["podium_delta"]>0


def test_journal_before_open_and_one_use(tmp_path):
    snap=tmp_path/"snapshot.json"
    out=tmp_path/"outcome.json"
    snap.write_text("{}")
    j=HoldoutJournal(tmp_path/"holdout")
    commit=j.commit({"manual_entry":True},snap)
    assert j.commitment.exists() and not out.exists()
    out.write_text("[1]")
    assert j.consume(out,sha(out),commit)==b"[1]"
    with pytest.raises(ValueError,match="ALREADY_OPENED"):
        j.consume(out,sha(out),commit)


def test_tamper_rejected_prior_to_outcome_io(tmp_path):
    snap=tmp_path/"snapshot.json"
    snap.write_text("{}")
    j=HoldoutJournal(tmp_path/"holdout")
    commit=j.commit({},snap)
    j.commitment.write_text('{"fake":1}')
    with pytest.raises(ValueError,match="INTEGRITY"):
        j.consume(tmp_path/"absent", "a"*64, commit)
    j=HoldoutJournal(tmp_path/"journal")
    commit=j.commit({},snap)
    j.path.write_text(j.path.read_text().rstrip())
    with pytest.raises(ValueError,match="INTEGRITY"):
        j.consume(tmp_path/"absent", "a"*64, commit)


def test_outcome_corruption_consumes_slot(tmp_path):
    p=tmp_path/"snap"
    p.write_text("{}")
    j=HoldoutJournal(tmp_path/"holdout")
    commit=j.commit({},p)
    with pytest.raises(ValueError,match="HASH_MISMATCH"):
        j.consume(p,"f"*64,commit)
    with pytest.raises(ValueError,match="ALREADY_OPENED"):
        j.consume(p,sha(p),commit)


def test_rolling_scope_and_contamination():
    rules=config("tournament")
    b=RollingTournamentBacktester(rules,config("rivals"),catalogue(32,rules),500)
    r=synthetic(170)
    with pytest.raises(ValueError,match="REAL_WINDOW_METADATA_REQUIRED"):
        b.run(r,kind="REAL")
    assert b.run(r,clean_mask=np.zeros(len(r),bool))["status"]=="INSUFFICIENT_CLEAN_WINDOWS"
    result=b.run(r,scenario_count=48,max_windows=2)
    w,following=result["windows"]
    assert following["origin"]==w["outer_end"] and following["outer_start"]>w["outer_end"]
    assert not w["variants"][1]["ml_gate"]["passed"]
    assert result["data_kind"]=="SYNTHETIC_FIXTURE"
    assert w["origin"]<w["outer_start"]<=w["outer_end"] and w["outer_end"]-w["outer_start"]==24
    assert w["kkt"]["kkt_map"]<=1e-8
    assert {x["mode"] for x in w["variants"]}=={"kappa_zero","ml"}


def test_shadow_cli_and_gate(tmp_path):
    p=tmp_path/"input.json"
    dst=tmp_path/"run"
    assert main(["make-fixture","--out",str(p)])==0
    result=main(["shadow-run","--input",str(p),"--out",str(dst),"--scenarios","48"])
    saved=json.loads((dst/"forecast_commit.json").read_bytes())["forecast"]
    assert not saved["applicable_to_real_account"] and saved["manual_entry"]
    assert (saved["manual_proposal"] is None)==(result==2)
    assert not list(dst.glob("*.csv"))
    altered=json.loads(p.read_bytes())
    altered["returns"][0][0]+=.1
    p.write_text(json.dumps(altered))
    assert main(["shadow-run","--input",str(p),"--out",str(tmp_path/"bad")])==2
    assert not (tmp_path/"bad").exists()
