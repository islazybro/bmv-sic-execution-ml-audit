"""Standalone entry point for the shared block-e-null-ppc command."""
import argparse
from pathlib import Path
import sys
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reto_quant_v2.audit_commands import add_block_e, execute_block_e


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_block_e(parser)
    return execute_block_e(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
