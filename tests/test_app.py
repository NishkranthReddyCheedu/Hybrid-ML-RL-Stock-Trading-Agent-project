from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_dashboard_renders_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    if not (APP.parent / "data" / "metrics.csv").exists():
        pytest.skip("no exported app data")
    at = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert "Not financial advice" in at.warning[0].value
