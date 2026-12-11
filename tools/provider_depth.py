"""Standalone entry point for the shared provider-depth command."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reto_quant_v2.provider_depth import add_arguments, execute
from reto_quant_v2.bar_history import _phantom_trailing_bar
from reto_quant_v2.provider_depth import (COHORT, COHORT_ISINS, END, LISTING_COLUMNS, TYPES,
                                           _quarter, audit, audit_symbol)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return execute(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
