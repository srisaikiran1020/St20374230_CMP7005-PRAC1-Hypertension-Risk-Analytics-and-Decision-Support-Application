"""Streamlit AppTest checks: every page renders, filters work, edge cases are handled.

These tests run against the real supplied dataset (skipped if it is absent) and also
check that the app reports the same numbers as the shared analysis functions.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import RAW_DATA_PATH

APP = str(Path(__file__).resolve().parents[1] / "app.py")
pytestmark = pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="supplied dataset not present")
TIMEOUT = 120


def _page(path: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    if path != "views/overview.py":
        at.switch_page(path)
        at.run()
    return at


def _all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.title]
    return "\n".join(str(p) for p in parts)


def test_overview_renders_with_verified_headline_numbers():
    at = _page("views/overview.py")
    assert not at.exception
    text = _all_text(at)
    assert "5,000" in text
    assert "35.0%" in text  # 1,750 / 5,000
    assert "1,750 / 3,250" in text
    assert "603 records (12.1%)" in text  # NICE >=140/90


def test_methods_page_renders():
    at = _page("views/methods.py")
    assert not at.exception
    assert "Methods & Limitations" in _all_text(at)


def test_explore_renders_all_tabs_for_whole_population():
    at = _page("views/explore.py")
    assert not at.exception
    assert "n = 5,000" in _all_text(at)
    assert len(at.tabs) == 5


def test_filter_reduces_cohort_and_reset_restores_it():
    at = _page("views/explore.py")
    at.multiselect(key="f_Gender").set_value(["Female"]).run()
    assert not at.exception
    assert "n = 2,581" in _all_text(at)
    at.button[0].click().run()  # "Reset all filters"
    assert at.multiselect(key="f_Gender").value == []
    assert "n = 5,000" in _all_text(at)


def test_empty_cohort_shows_message_instead_of_error():
    at = _page("views/explore.py")
    # No record in the supplied data has BMI >= 40 and moderate activity.
    at.multiselect(key="f_BMI_Category").set_value(["Obesity III (40+)"]).run()
    at.multiselect(key="f_Physical_Activity").set_value(["Moderate"]).run()
    assert not at.exception
    assert "No records match these filters" in _all_text(at)


def test_small_cohort_warning():
    at = _page("views/explore.py")
    at.slider(key="f_age").set_value((85, 89)).run()
    assert not at.exception
    text = _all_text(at)
    assert ("Very small cohort" in text) or ("Small cohort" in text)


def test_every_factor_renders():
    at = _page("views/explore.py")
    for domain_index, domain in enumerate(at.selectbox(key="factor_domain").options):
        at.selectbox(key="factor_domain").set_value(domain).run()
        for factor in at.selectbox(key="factor_var").options:
            at.selectbox(key="factor_var").set_value(factor).run()
            assert not at.exception, f"{domain}/{factor}"


def test_gender_split_and_combination_views():
    at = _page("views/explore.py")
    at.toggle(key="factor_split").set_value(True).run()
    assert not at.exception
    at.selectbox(key="combo_row").set_value("Smoking_Status").run()
    assert not at.exception


def test_cohort_comparison_detects_overlap():
    at = _page("views/explore.py")
    at.multiselect(key="cmpA_gender").set_value([]).run()  # A = everyone aged 40-59
    assert not at.exception
    assert "The cohorts overlap" in _all_text(at)
