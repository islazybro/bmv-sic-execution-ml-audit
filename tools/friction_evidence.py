"""Standalone entry point for the shared friction-evidence command."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reto_quant_v2.audit_commands import add_friction, execute_friction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_friction(parser)
    return execute_friction(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
