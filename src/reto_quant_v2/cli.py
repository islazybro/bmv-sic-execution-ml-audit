"""Command line for local research. No portal client is present."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
import numpy as np
from .backtest import RollingTournamentBacktester
from .configuration import config
from .data import ingest
from .fixtures import catalogue,snapshot,synthetic
from .panel import FixturePanel
from .provider_acceptance import provider_acceptance
from .rivals_posterior import abc_update
from .shadow import HoldoutJournal,canonical,digest,write_exclusive

PROFILES=("codo_eficiente","competitivo_concentrado")


def parser():
    root=argparse.ArgumentParser(prog="reto-quant-v2")
    sub=root.add_subparsers(dest="cmd",required=True)
    f=sub.add_parser("make-fixture")
    f.add_argument("--out",required=True,type=Path)
    f.add_argument("--regime",choices=("null","linear","interaction"),default="null")
    v=sub.add_parser("ingest-validate")
    v.add_argument("--input",required=True,type=Path)
    v.add_argument("--metadata",required=True,type=Path)
    v.add_argument("--as-of",required=True)
    v.add_argument("--cutoff",required=True)
    v.add_argument("--out",type=Path)
    acceptance=sub.add_parser("provider-acceptance")
    for name in ("prices","adjusted","actions","fx","reference"):
        acceptance.add_argument("--"+name,required=True,type=Path)
    acceptance.add_argument("--universe","--delisted",required=True,type=Path)
    for name in ("terms","calendar"):
        acceptance.add_argument("--"+name,type=Path)
    acceptance.add_argument("--terms-sha256")
    acceptance.add_argument("--minimum-active",type=int,default=30)
    acceptance.add_argument("--minimum-coverage",type=float,default=.95)
    acceptance.add_argument("--minimum-overlap",type=int,default=20)
    acceptance.add_argument("--minimum-correlation",type=float,default=.95)
    acceptance.add_argument("--max-mae-mxn",type=float,default=2.)
    acceptance.add_argument("--split-tolerance",type=Decimal,default=Decimal("1e-8"))
    acceptance.add_argument("--adjusted-price-tick",type=Decimal,
                            help="Tick documentado de adjusted_close (hasta 0.0001)")
    acceptance.add_argument("--out",required=True,type=Path)
    for name in ("synthetic-backtest","shadow-run"):
        a=sub.add_parser(name)
        a.add_argument("--profile",choices=PROFILES,default=PROFILES[0])
        a.add_argument("--budget",type=float)
        a.add_argument("--entrants",type=int,default=500)
        a.add_argument("--scenarios",type=int,default=256)
        a.add_argument("--rules",type=Path)
        a.add_argument("--rivals",type=Path)
        a.add_argument("--rival-calibration",type=Path)
        a.add_argument("--out",required=True,type=Path)
        if name=="shadow-run":
            a.add_argument("--input",required=True,type=Path)
            a.add_argument("--as-of")
            a.add_argument("--fundamental",action="store_true")
        else:
            a.add_argument("--cost-sensitivity-out", type=Path, help="Separate fixed-notional audit using sealed Block B")
            a.add_argument("--windows",type=int,default=2)
            a.add_argument("--model",choices=("multivariate_t_har","multivariate_normal","block_bootstrap"),action="append")
    o=sub.add_parser("holdout-open")
    o.add_argument("--run",required=True,type=Path)
    o.add_argument("--outcome",required=True,type=Path)
    o.add_argument("--outcome-sha256",required=True)
    o.add_argument("--commit-sha256",required=True)
    from .audit_commands import register
    register(sub)
    return root


def runtime(a,n):
    rules=config("tournament",a.rules)
    if (rules["manual_order_entry_only"] is not True or rules["short_selling_allowed"] is not False
            or rules["policy_c"]!="PENDING_NO_0_10"):
        raise ValueError("UNSUPPORTED_TOURNAMENT_RULES")
    families=config("rivals",a.rivals)
    posterior = None
    if a.rival_calibration:
        calibration = json.loads(a.rival_calibration.read_bytes())
        if calibration.get("data_kind")!="SYNTHETIC_FIXTURE":
            raise ValueError("REAL_RIVAL_CALIBRATION_NOT_ENABLED")
        posterior = abc_update(calibration["fields"],families,calibration["alpha"],rules["seed"],
                               nu=rules["nu"])
    return rules,RollingTournamentBacktester(rules,families,catalogue(n,rules),a.entrants,a.profile,a.budget,
                                             posterior=posterior)


def main(argv=None):
    a=parser().parse_args(argv)
    try:
        if hasattr(a, "audit_handler"):
            return a.audit_handler(a)
        if a.cmd=="provider-acceptance":
            paths = {name:getattr(a,name) for name in ("prices","adjusted","actions","fx","universe","reference","terms","calendar")
                     if getattr(a,name) is not None}
            result = provider_acceptance(paths,a.terms_sha256,minimum_active=a.minimum_active,
                minimum_coverage=a.minimum_coverage,minimum_overlap=a.minimum_overlap,
                minimum_corr=a.minimum_correlation,max_mae_mxn=a.max_mae_mxn,split_tolerance=a.split_tolerance,
                adjusted_price_tick=a.adjusted_price_tick)
            write_exclusive(a.out,canonical(result))
            print(canonical({"status":result["status"],"codes":result["codes"]}).decode(),end="")
            return 0 if result["status"]=="PASS" else 2
        if a.cmd=="ingest-validate":
            result=ingest(a.input,a.metadata,a.as_of,a.cutoff)
            if a.out:
                write_exclusive(a.out,canonical(result))
            print(canonical(result).decode(),end="")
            return 0 if result["fit_allowed_on_full_input"] else 2
        if a.cmd=="make-fixture":
            write_exclusive(a.out,canonical(snapshot(regime=a.regime)))
            return 0
        if a.cmd=="holdout-open":
            data=HoldoutJournal(a.run).consume(a.outcome,a.outcome_sha256,a.commit_sha256)
            print(canonical({"state":"OPENED_ONCE","outcome_bytes":len(data)}).decode(),end="")
            return 0
        if a.cmd=="synthetic-backtest":
            if not 1<=a.windows<=5:
                raise ValueError("INVALID_WINDOW_BUDGET")
            rules,b=runtime(a,32)
            result={"data_kind":"SYNTHETIC_FIXTURE","profile":a.profile,"rules":rules,"runs":[]}
            from .ml import ladder_evaluation
            result["predictive_ladder"]={}
            cost_ledger = [] if a.cost_sensitivity_out else None
            if a.cost_sensitivity_out and (a.cost_sensitivity_out.exists() or a.cost_sensitivity_out.resolve() == a.out.resolve()):
                raise ValueError("COST_AUDIT_REQUIRES_NEW_DISTINCT_OUTPUT")
            for regime in ("null","linear","interaction"):
                matrix=synthetic(seed=rules["seed"],regime=regime)
                result["predictive_ladder"][regime]=ladder_evaluation(matrix,119)
                for mode in (a.model or ("multivariate_normal","multivariate_t_har")):
                    out=b.run(matrix,a.scenarios,mode=mode,max_windows=a.windows,cost_ledger=cost_ledger)
                    result["runs"].append({"regime":regime}|out)
            if cost_ledger is not None:
                from .audit_commands import ROOT
                from .backtest import cost_sensitivity
                from .data import sha
                path = ROOT / "artifacts" / "friction-execution-v1-report.json"
                evidence = json.loads(path.read_bytes())["block_b_missing_and_floors"]["by_bucket"]
                audit = cost_sensitivity(cost_ledger, evidence)
                audit.update(data_kind="SYNTHETIC_FIXTURE", spread_evidence_sha256=sha(path),
                             backtest_sha256=digest(canonical(result)))
                write_exclusive(a.cost_sensitivity_out,canonical(audit))
            write_exclusive(a.out,canonical(result))
            return 0
        panel=json.loads(a.input.read_bytes())
        if panel.get("data_kind")!="SYNTHETIC_FIXTURE":
            raise ValueError("REAL_SHADOW_PROVIDER_PENDING_PHASE_2")
        dates=panel["dates"]
        bound=a.as_of or panel["as_of_date"]
        selected=[(d,r) for d,r in zip(dates,panel["returns"],strict=True) if d<=bound]
        prefix=[d for d,_ in selected]
        x=np.asarray([r for _,r in selected],dtype=float)
        if (x.ndim!=2 or x.shape[1]<30 or prefix!=sorted(set(prefix)) or prefix[-1]!=bound
                or (a.as_of is None and dates!=prefix)):
            raise ValueError("INVALID_SNAPSHOT")
        schema=panel.get("fixture_schema",1)
        generated=snapshot(len(x) if schema==2 else len(dates),x.shape[1],panel["generator"],panel["seed"],schema=schema)
        if prefix!=generated["dates"][:len(x)] or not np.array_equal(x,generated["returns"][:len(x)]):
            raise ValueError("UNVERIFIED_SYNTHETIC_FIXTURE")
        rules,b=runtime(a,x.shape[1])
        if len(x)<b.risk_window:
            raise ValueError("INSUFFICIENT_HISTORY")
        origin=len(x)-1
        fixture=FixturePanel(x,b.fixture_catalogue,prefix)
        result,_,_=b.commitment(fixture,origin,origin,a.scenarios,fundamental=a.fundamental)
        prefix_binding=digest(canonical({"dates":prefix,"returns":x.tolist(),"generator":panel["generator"],
                                         "seed":panel["seed"],"fixture_schema":schema}))
        result.update(profile=a.profile,n=b.entrants,seed=rules["seed"],input_sha256=prefix_binding)
        gate=result["stop_gate"]
        commit=HoldoutJournal(a.out).commit(result,snapshot_sha256=prefix_binding)
        print(canonical({"forecast_commit_sha256":commit,"stop_codes":gate["codes"],
                         "manual_proposal":result["manual_proposal"],
                         "mode":"STRICT_NO_TRADE","data_kind":"SYNTHETIC_FIXTURE"}).decode(),end="")
        return 0 if gate["passed"] else 2
    except (ValueError,KeyError,OSError,TypeError,ArithmeticError) as error:
        print(str(error),file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
