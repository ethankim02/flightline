"""Smoke test: the dashboard renders on the bundled demo data without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_dashboard_renders_with_and_without_ground_truth():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert {m.label for m in at.metric} >= {"Grounded now", "Model alarm"}
    at.toggle[0].set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
