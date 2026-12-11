"""Streamlit helpers shared by all pages: cached data, styling and interpretation text."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import MIN_RELIABLE_N, PROJECT_ROOT, display_name
from src.data_loader import load_raw_data
from src.models import MODEL_NUMERIC, fit_main_model
from src.pipeline import build_analysis_dataset
from src.sensitivity import alcohol_sensitivity, compare_model_under_imputation
from src.statistics import describe_strength_v

CSS_PATH: Path = PROJECT_ROOT / "assets" / "styles.css"

DISCLAIMER = (
    "<b>Population-level education and decision support only.</b> HyperScope describes patterns in a supplied "
    "dataset. It does not diagnose, predict or assess individual patients, and it does not replace clinical judgement "
    "or NICE guidance."
)


@st.cache_data(show_spinner="Loading and preparing the dataset…")
def get_data() -> pd.DataFrame:
    """Analysis-ready dataset (raw CSV → preprocessing → features), cached for the session."""
    return build_analysis_dataset()


@st.cache_data(show_spinner=False)
def get_raw() -> pd.DataFrame:
    return load_raw_data()


@st.cache_data(show_spinner="Fitting the adjusted model…")
def get_main_model() -> tuple[pd.DataFrame, dict]:
    return fit_main_model(get_data())


@st.cache_data(show_spinner="Running the missing-data scenarios…")
def get_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from src.models import MAIN_MODEL_FORMULA, model_dataset

    data = get_data()
    alcohol = alcohol_sensitivity(data)
    imputed = compare_model_under_imputation(model_dataset(data), MAIN_MODEL_FORMULA, MODEL_NUMERIC, ["Age_Group", "Gender"])
    return alcohol, imputed, dict(imputed.attrs)


def apply_style() -> None:
    """Inject the project stylesheet (once per page run)."""
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(f"<div class='hs-disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(f"<div class='hs-card'><div class='label'>{label}</div><div class='value'>{value}</div>"
                f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def note(title: str, body: str) -> None:
    st.markdown(f"<div class='hs-note'><h4>{title}</h4>{body}</div>", unsafe_allow_html=True)


def warning_box(text: str) -> None:
    st.markdown(f"<div class='hs-warning'>{text}</div>", unsafe_allow_html=True)


def fmt_pct(value: float, digits: int = 1) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}%"


def fmt_p(p: float) -> str:
    if p is None or math.isnan(p):
        return "not estimable"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def interpret_prevalence(table: pd.DataFrame, group: str, test: dict, trend: dict | None, cohort_n: int) -> str:
    """Plain-English summary generated from the computed numbers for the current cohort."""
    usable = table[table["n"] >= MIN_RELIABLE_N]
    if usable.empty:
        return "Every group in this cohort has fewer than 30 records, so no comparison is reliable."
    low = usable.loc[usable["prevalence_pct"].idxmin()]
    high = usable.loc[usable["prevalence_pct"].idxmax()]
    name = display_name(group).lower()
    text = (f"Within the selected cohort (n = {cohort_n:,}), prevalence of the dataset's hypertension label ranges from "
            f"<b>{low['prevalence_pct']:.1f}%</b> ({low[group]}) to <b>{high['prevalence_pct']:.1f}%</b> ({high[group]}), "
            f"a gap of <b>{high['prevalence_pct'] - low['prevalence_pct']:.1f} percentage points</b>. ")
    if not math.isnan(test.get("p_value", math.nan)):
        text += (f"The association between {name} and the label is <b>{describe_strength_v(test['cramers_v'])}</b> "
                 f"(Cramér's V = {test['cramers_v']:.2f}; χ² {fmt_p(test['p_value'])}). ")
    if trend and not math.isnan(trend.get("z", math.nan)):
        direction = "rises" if trend["z"] > 0 else "falls"
        text += f"Prevalence {direction} across the ordered groups (trend test {fmt_p(trend['p_value'])}). "
    overlap = (high["ci_low_pct"] <= low["ci_high_pct"])
    if overlap:
        text += "The 95% confidence intervals of the highest and lowest groups overlap, so the difference is uncertain. "
    text += "This is a crude (unadjusted) comparison of groups. It does not describe the risk for any individual."
    return text
