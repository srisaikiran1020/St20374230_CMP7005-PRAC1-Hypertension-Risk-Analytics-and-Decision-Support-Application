"""Section 2 — Interactive Visualisation: explore the patterns found in the analysis, for any cohort."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src import charts
from src.cohorts import CohortFilter, apply_filter, cohort_summary, compare_cohorts, reliability, two_way_prevalence
from src.config import CATEGORY_ORDERS, MIN_CELL_N, MIN_RELIABLE_N, NOT_RECORDED, display_name
from src.statistics import chi_square_test, cochran_armitage_trend, compare_numeric, describe_strength_g, prevalence_table
from views.shared import (
    apply_style, csv_bytes, disclaimer, fmt_p, fmt_pct, get_data, get_main_model, get_sensitivity,
    interpret_prevalence, kpi, note, warning_box,
)

apply_style()
data = get_data()

# ------------------------------------------------------------------ sidebar filters
FILTER_COLUMNS: dict[str, str] = {
    "Gender": "Gender",
    "BMI_Category": "BMI category",
    "Physical_Activity": "Physical activity",
    "Salt_Intake": "Salt intake",
    "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level",
    "Family_History_HTN": "Family history of hypertension",
}
AGE_MIN, AGE_MAX = int(math.floor(data["Age"].min())), int(math.ceil(data["Age"].max()))


def _levels(column: str) -> list[str]:
    series = data[column]
    return [str(c) for c in series.cat.categories if (series == c).any()]


def reset_filters() -> None:
    st.session_state["f_age"] = (AGE_MIN, AGE_MAX)
    for column in FILTER_COLUMNS:
        st.session_state[f"f_{column}"] = []


if "f_age" not in st.session_state:
    reset_filters()

with st.sidebar:
    st.markdown("### Cohort filters")
    st.caption("Leave a filter empty to include everyone. Filters apply to every tab except *Adjusted associations*, "
               "which always uses the whole dataset.")
    st.slider("Age (years)", AGE_MIN, AGE_MAX, key="f_age")
    for column, label in FILTER_COLUMNS.items():
        st.multiselect(label, _levels(column), key=f"f_{column}", placeholder="All")
    st.button("Reset all filters", on_click=reset_filters, width="stretch", type="secondary")

cohort_def = CohortFilter(
    age_range=st.session_state["f_age"] if tuple(st.session_state["f_age"]) != (AGE_MIN, AGE_MAX) else None,
    categories={c: st.session_state[f"f_{c}"] for c in FILTER_COLUMNS if st.session_state[f"f_{c}"]},
)
cohort = apply_filter(data, cohort_def)
summary = cohort_summary(cohort)

# ------------------------------------------------------------------ header
st.title("Interactive Visualisation")
st.caption("Explore how the dataset's hypertension label varies across population groups. Each view shows sample "
           "sizes and 95% confidence intervals.")
disclaimer()

badge = (f"<div class='hs-cohort'><b>Current cohort:</b> {cohort_def.describe()} · <b>n = {summary['n']:,}</b>"
         f" ({100 * summary['n'] / len(data):.1f}% of records)")
if summary["n"]:
    badge += (f" · label prevalence <b>{fmt_pct(summary['prevalence_pct'])}</b> "
              f"(95% CI {summary['ci_low_pct']:.1f}–{summary['ci_high_pct']:.1f}%) · median age {summary['median_age']:.1f}")
st.markdown(badge + "</div>", unsafe_allow_html=True)

if summary["reliability"] == "empty":
    warning_box("<b>No records match these filters.</b> Widen the age range or remove a filter, or use "
                "<i>Reset all filters</i> in the sidebar.")
    st.stop()
if summary["reliability"] == "insufficient":
    warning_box(f"<b>Very small cohort (n = {summary['n']}).</b> With fewer than {MIN_RELIABLE_N} records, estimates are "
                "too unstable to interpret. The charts are shown for transparency only.")
elif summary["reliability"] == "limited":
    warning_box(f"<b>Small cohort (n = {summary['n']}).</b> Confidence intervals will be wide, so treat differences cautiously.")

tab_factor, tab_combo, tab_compare, tab_bp, tab_adjusted = st.tabs([
    "Risk factor explorer", "Lifestyle combinations", "Compare cohorts", "Blood pressure context", "Adjusted associations",
])

# ------------------------------------------------------------------ evidence notes (from the notebook analysis)
EVIDENCE: dict[str, str] = {
    "Age_Group": "Age shows the steepest gradient of any variable, and it confounds several other factors "
                 "(smoking, stress, sleep). Check age before interpreting any other pattern.",
    "Gender": "Men have higher prevalence in every age band, and the gap remains after adjustment. Men in this "
              "dataset also have larger waists and more heavy drinking, which explains part of the difference.",
    "BMI_Category": "Prevalence rises with each WHO BMI band. Very few records are underweight (n = 40) or in "
                    "Obesity III (n = 20), so those bars are imprecise.",
    "Waist_Risk": "Uses sex-specific WHO thresholds (men 94/102 cm, women 80/88 cm). Waist and BMI are strongly "
                  "correlated (ρ ≈ 0.76), so they largely measure the same thing.",
    "Salt_Intake": "The strongest modifiable gradient in the dataset. It remains after adjustment for age, gender and "
                   "other factors. The categories are self-reported and undefined.",
    "Physical_Activity": "Prevalence falls steadily with activity level, and the pattern remains after adjustment. "
                         "Reverse causation is possible (people who are less well may be less active).",
    "Alcohol_Consumption": "Over a quarter of answers are blank (shown as ‘Not recorded’). There is no ‘None’ option. "
                           "Blanks have the lowest prevalence, which fits them being largely non-drinkers. The heavy "
                           "drinking association only disappears under an extreme ‘all blanks are heavy drinkers’ assumption.",
    "Smoking_Status": "<b>Age confounding:</b> former smokers look worst here only because they are ~11 years older on "
                      "average. After age adjustment, former smoking is not associated with the label and current "
                      "smoking is. Compare by age group using the age filter.",
    "Stress_Level": "<b>Hidden by age:</b> high-stress groups are younger, which masks the association. After adjusting "
                    "for age and gender the gradient is much stronger than it looks here.",
    "Sleep_Group": "Shorter sleep goes with higher prevalence, but short sleep goes with high stress. After "
                   "adjusting for stress, age and gender, sleep is no longer independently associated.",
    "Family_History_HTN": "Family history is associated with roughly double the odds after adjustment. It is "
                          "non-modifiable but useful for targeting monitoring.",
    "Glucose_Category": "Higher fasting glucose goes with higher prevalence, consistent with cardiometabolic "
                        "clustering. The UK diagnoses diabetes with HbA1c, so these bands are indicative only.",
}

FACTORS: dict[str, list[str]] = {
    "Demographic": ["Age_Group", "Gender"],
    "Body size": ["BMI_Category", "Waist_Risk"],
    "Lifestyle": ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption", "Smoking_Status", "Stress_Level", "Sleep_Group"],
    "Clinical": ["Family_History_HTN", "Glucose_Category"],
}
NUMERIC_FOR: dict[str, str] = {
    "Age_Group": "Age", "BMI_Category": "BMI", "Waist_Risk": "Waist_Circumference_cm", "Sleep_Group": "Sleep_Hours",
    "Glucose_Category": "Fasting_Glucose_mg_dL",
}
NOMINAL = {"Gender", "Smoking_Status", "Family_History_HTN"}

with tab_factor:
    c1, c2, c3 = st.columns([1, 1.6, 1])
    domain = c1.selectbox("Area", list(FACTORS), key="factor_domain")
    factor = c2.selectbox("Characteristic", FACTORS[domain], format_func=display_name, key="factor_var")
    split = c3.toggle("Split by gender", value=False, disabled=factor == "Gender", key="factor_split")

    groups = [factor, "Gender"] if split and factor != "Gender" else [factor]
    table = prevalence_table(cohort, groups)
    test = chi_square_test(cohort, factor)
    trend = None if factor in NOMINAL else cochran_armitage_trend(cohort, factor)

    left, right = st.columns([1.7, 1])
    with left:
        fig = charts.prevalence_bars(table, factor, f"Hypertension label by {display_name(factor).lower()}",
                                     colour_by="Gender" if len(groups) == 2 else None,
                                     reference_pct=summary["prevalence_pct"], reference_label="Cohort average")
        st.plotly_chart(fig)
        small = table[table["n"] < MIN_RELIABLE_N]
        if not small.empty:
            warning_box(f"{len(small)} group(s) have fewer than {MIN_RELIABLE_N} records (hatched bars). Do not interpret them.")
        if NOT_RECORDED in set(table[factor].astype(str)):
            st.caption("‘Not recorded’ = the answer was blank in the source file. It is shown for transparency and "
                       "excluded from the statistical tests.")
    with right:
        note("What this shows (current cohort)", interpret_prevalence(prevalence_table(cohort, factor), factor, test, trend, summary["n"]))
        st.write("")
        note("Evidence note from the full analysis", EVIDENCE.get(factor, ""))

    if factor in NUMERIC_FOR:
        numeric = NUMERIC_FOR[factor]
        d1, d2 = st.columns([1.3, 1])
        with d1:
            st.plotly_chart(charts.distribution_by_htn(cohort, numeric, f"{display_name(numeric)} by hypertension label"))
        with d2:
            if cohort["HTN"].nunique() == 2 and cohort[numeric].notna().sum() > 10:
                res = compare_numeric(cohort, numeric)
                note("Size of the difference",
                     f"Mean {display_name(numeric).lower()}: <b>{res['mean_yes']:.1f}</b> (label Yes, n = {res['n_yes']:,}) vs "
                     f"<b>{res['mean_no']:.1f}</b> (No, n = {res['n_no']:,}).<br>Hedges' g = <b>{res['hedges_g']:.2f}</b> "
                     f"(95% CI {res['g_ci_low']:.2f}–{res['g_ci_high']:.2f}), a <b>{describe_strength_g(res['hedges_g'])}</b> "
                     f"standardised difference. Welch t-test {fmt_p(res['welch_p'])}; Mann–Whitney {fmt_p(res['mwu_p'])}.<br>"
                     "The boxes overlap heavily: the groups differ on average, but the variable cannot sort individuals.")
            else:
                st.info("Both label groups need records in this cohort to compare distributions.")

    export = table.copy()
    export.insert(0, "cohort", cohort_def.describe())
    st.download_button("Download this summary (CSV)", csv_bytes(export.round(2)),
                       f"hyperscope_{factor.lower()}_prevalence.csv", "text/csv", key="dl_factor")

