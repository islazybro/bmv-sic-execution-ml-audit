"""Shared parsers for local audit commands and their standalone launchers."""
import json
from pathlib import Path

from .friction_evidence import PREREGISTRATION_SHA256, run_friction_evidence_v1

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "pyproject.toml").is_file():
    ROOT = Path.cwd()


def add_friction(parser):
    parser.add_argument("--legacy-dir", type=Path, required=True)
    parser.add_argument("--rules-version", choices=("v1", "v1_1"), default="v1")
    parser.add_argument("--ohlcv", type=Path, help="Optional local OHLCV for the preregistered Holm family")
    parser.add_argument("--capture-specs", type=Path, help="Predeclared local capture tuples for prospective A/B")
    parser.add_argument("--split-cutoff", help="Last predeclared training date for v1_1")
    parser.add_argument("--provider-probe-dir", type=Path, default=ROOT / "runs" / "provider_probe")
    parser.add_argument("--yahoo-cache", type=Path, default=ROOT / "runs" / "friction_v1" / "yahoo_ohlcv_cache_20261001_20261113.json")
    parser.add_argument("--prereg", type=Path, default=ROOT / "docs" / "PREREGISTRO_FRICCION_EJECUCION_V1.md")
    parser.add_argument("--prereg-sha256", default=PREREGISTRATION_SHA256)
    parser.add_argument("--out", type=Path, required=True)


def execute_friction(args):
    if args.out.exists():
        raise FileExistsError(args.out)

    if args.rules_version == "v1_1":
        from .friction_evidence import prospective_evidence
        if not args.capture_specs or not args.split_cutoff:
            raise ValueError("V1_1_REQUIRES_PREDECLARED_CAPTURES_AND_SPLIT")
        report = prospective_evidence(args.legacy_dir, args.capture_specs, args.split_cutoff,
                                      ROOT / "docs" / "PREREGISTRO_FRICCION_EJECUCION_V1_1.md", args.ohlcv)
    else:
        if args.capture_specs or args.split_cutoff or args.ohlcv:
            raise ValueError("V1_SPLIT_AND_CAPTURE_SPECS_ARE_FROZEN")
        report = run_friction_evidence_v1(
            legacy_dir=args.legacy_dir,
            provider_probe_dir=args.provider_probe_dir,
            yahoo_cache_path=args.yahoo_cache,
            prereg_path=args.prereg,
            expected_prereg_sha256=args.prereg_sha256,
        )
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(f"WROTE {args.out}")
    return 0


def add_block_e(parser):
    parser.add_argument("--legacy-dir", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, default=ROOT / "docs" / "PREREGISTRO_FRICCION_EJECUCION_V1.md")
    parser.add_argument("--prereg-sha256", default=PREREGISTRATION_SHA256)
    parser.add_argument("--b-perms", type=int, default=200)
    parser.add_argument("--power-draws", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)


def execute_block_e(args):
    if args.out.exists():
        raise FileExistsError(args.out)

    from .null_and_ppc import run_block_e_audit
    report = run_block_e_audit(
        legacy_dir=args.legacy_dir,
        prereg_path=args.prereg,
        expected_prereg_sha256=args.prereg_sha256,
        b_perms=args.b_perms,
        power_draws=args.power_draws,
        seed=args.seed,
        max_workers=args.workers,
    )
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(f"WROTE {args.out} status={report['status']}")
    return 0 if report["status"] == "PASS" else 1


def register(sub):
    from . import provider_depth
    from .friction_report import add_arguments, execute
    for name, configure, handler in (
        ("provider-depth", provider_depth.add_arguments, provider_depth.execute),
        ("friction-evidence", add_friction, execute_friction),
        ("block-e-null-ppc", add_block_e, execute_block_e),
        ("friction-report", add_arguments, execute),
    ):
        parser = sub.add_parser(name)
        configure(parser)
        parser.set_defaults(audit_handler=handler)
