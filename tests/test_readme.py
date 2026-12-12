"""Every table in the README is generated from results/; this fails if one drifts."""

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_readme_tables_match_results():
    if not (ROOT / "results" / "metrics.json").exists():
        pytest.skip("no results yet")
    mod = runpy.run_path(str(ROOT / "scripts" / "report_tables.py"))
    old_argv = sys.argv
    try:
        assert mod["main"](["--check"]) == 0
    finally:
        sys.argv = old_argv
