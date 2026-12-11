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

# ------------------------------------------------------------------ lifestyle combinations
COMBO_OPTIONS = ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption", "Smoking_Status", "Stress_Level",
                 "BMI_Category", "Age_Group", "Family_History_HTN"]
with tab_combo:
    st.markdown("Which **combinations** of characteristics mark the highest-burden groups? Each cell shows label "
                f"prevalence and the number of records. Cells with fewer than {MIN_CELL_N} records are greyed out.")
    k1, k2 = st.columns(2)
    row_var = k1.selectbox("Rows", COMBO_OPTIONS, index=0, format_func=display_name, key="combo_row")
    col_var = k2.selectbox("Columns", [c for c in COMBO_OPTIONS if c != row_var], index=0, format_func=display_name, key="combo_col")
    combo_data = cohort[(cohort[row_var].astype(str) != NOT_RECORDED) & (cohort[col_var].astype(str) != NOT_RECORDED)]
    combo = two_way_prevalence(combo_data, row_var, col_var)
    if combo.empty:
        st.info("No records in this cohort for the chosen combination.")
    else:
        st.plotly_chart(charts.prevalence_heatmap(combo, row_var, col_var,
                        f"Label prevalence: {display_name(row_var).lower()} × {display_name(col_var).lower()} (n = {len(combo_data):,})"))
        shown = combo[~combo["suppressed"]]
        if len(shown) >= 2:
            lo_cell, hi_cell = shown.loc[shown["prevalence_pct"].idxmin()], shown.loc[shown["prevalence_pct"].idxmax()]
            note("Reading the grid",
                 f"Lowest: <b>{lo_cell[row_var]} × {lo_cell[col_var]}</b> at {lo_cell['prevalence_pct']:.1f}% "
                 f"(95% CI {lo_cell['ci_low_pct']:.1f}–{lo_cell['ci_high_pct']:.1f}%, n = {int(lo_cell['n'])}). "
                 f"Highest: <b>{hi_cell[row_var]} × {hi_cell[col_var]}</b> at {hi_cell['prevalence_pct']:.1f}% "
                 f"(95% CI {hi_cell['ci_low_pct']:.1f}–{hi_cell['ci_high_pct']:.1f}%, n = {int(hi_cell['n'])}). "
                 "These are observed group rates, not a validated risk score. Groups may also differ in age and gender.")
        suppressed = int(combo["suppressed"].sum())
        if suppressed:
            st.caption(f"{suppressed} cell(s) suppressed because n < {MIN_CELL_N}.")
        st.download_button("Download grid (CSV)", csv_bytes(combo.round(2)), "hyperscope_combination.csv", "text/csv", key="dl_combo")

# ------------------------------------------------------------------ cohort comparison
def _cohort_controls(prefix: str, default_gender: list[str], default_age: tuple[int, int]) -> CohortFilter:
    age = st.slider("Age (years)", AGE_MIN, AGE_MAX, default_age, key=f"{prefix}_age")
    gender = st.multiselect("Gender", ["Female", "Male"], default=default_gender, key=f"{prefix}_gender", placeholder="All")
    extra_var = st.selectbox("Plus one characteristic (optional)", ["(none)"] + list(FILTER_COLUMNS)[1:] + ["Alcohol_Consumption"],
                             format_func=lambda c: c if c == "(none)" else display_name(c), key=f"{prefix}_var")
    categories: dict[str, list[str]] = {"Gender": gender}
    if extra_var != "(none)":
        categories[extra_var] = st.multiselect("Levels", _levels(extra_var), key=f"{prefix}_levels", placeholder="All")
    return CohortFilter(age_range=age, categories=categories)


with tab_compare:
    st.markdown("Define two groups and compare their label prevalence. This tab uses its own definitions and ignores "
                "the sidebar filters.")
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Cohort A**")
        def_a = _cohort_controls("cmpA", ["Male"], (40, 59))
    with cb:
        st.markdown("**Cohort B**")
        def_b = _cohort_controls("cmpB", ["Female"], (40, 59))
    cohort_a, cohort_b = apply_filter(data, def_a), apply_filter(data, def_b)
    sum_a, sum_b = cohort_summary(cohort_a), cohort_summary(cohort_b)
    m1, m2, m3 = st.columns(3)
    with m1:
        kpi("Cohort A", fmt_pct(sum_a["prevalence_pct"]), f"n = {sum_a['n']:,} · {def_a.describe()}")
    with m2:
        kpi("Cohort B", fmt_pct(sum_b["prevalence_pct"]), f"n = {sum_b['n']:,} · {def_b.describe()}")
    comparison = compare_cohorts(cohort_a, cohort_b)
    with m3:
        if math.isnan(comparison["difference_pp"]):
            kpi("Difference (A − B)", "–", "one cohort is empty")
        else:
            kpi("Difference (A − B)", f"{comparison['difference_pp']:+.1f} pp",
                f"95% CI {comparison['ci_low_pp']:+.1f} to {comparison['ci_high_pp']:+.1f} pp (Newcombe)")
    st.write("")
    for label, s in [("A", sum_a), ("B", sum_b)]:
        if reliability(s["n"]) in ("empty", "insufficient"):
            warning_box(f"Cohort {label} has {s['n']} records, too few for a reliable estimate.")
    if comparison["identical"]:
        warning_box("Cohorts A and B contain exactly the same records.")
    elif comparison["overlapping"]:
        warning_box(f"<b>The cohorts overlap:</b> {comparison['overlap']:,} records belong to both. The confidence interval "
                    "assumes independent groups, so it is only approximate here.")
    if sum_a["n"] and sum_b["n"]:
        verdict = ("The interval excludes zero, so the groups differ beyond what chance alone would usually produce."
                   if comparison["ci_excludes_zero"] else
                   "The interval includes zero, so the data are consistent with no difference.")
        note("Interpretation", f"{verdict} Differences between cohorts may reflect other characteristics (e.g. age) "
                               "that also differ between them. They do not show that changing one characteristic changes risk.")
        desc = pd.DataFrame([
            {"Cohort": "A", **{k: sum_a[k] for k in ("n", "events", "prevalence_pct", "ci_low_pct", "ci_high_pct", "median_age", "female_pct", "median_bmi")}},
            {"Cohort": "B", **{k: sum_b[k] for k in ("n", "events", "prevalence_pct", "ci_low_pct", "ci_high_pct", "median_age", "female_pct", "median_bmi")}},
        ]).round(1)
        st.dataframe(desc.rename(columns={"prevalence_pct": "prevalence %", "ci_low_pct": "CI low %", "ci_high_pct": "CI high %",
                                          "median_age": "median age", "female_pct": "% female", "median_bmi": "median BMI"}),
                     hide_index=True)
        st.download_button("Download comparison (CSV)", csv_bytes(desc), "hyperscope_cohort_comparison.csv", "text/csv", key="dl_cmp")

# ------------------------------------------------------------------ blood pressure context
with tab_bp:
    b1, b2 = st.columns([1.5, 1])
    with b1:
        st.plotly_chart(charts.bp_scatter(cohort, f"Recorded systolic vs diastolic BP (n = {summary['n']:,})"))
    with b2:
        n_c = summary["n"]
        nice = int(cohort["NICE_Clinic_Threshold"].sum())
        label_yes = int(cohort["HTN"].sum())
        note("Why BP is not shown as a ‘risk factor’",
             "The hypertension label is <b>defined by</b> these readings (≥130 systolic or ≥80 diastolic). Every point "
             "above or to the right of the dashed lines is labelled ‘Yes’. Relating BP to the label would be circular, "
             "so BP is used here only to describe the population.")
        st.write("")
        note("Threshold lens for this cohort",
             f"Dataset label (≥130/80): <b>{label_yes:,}</b> records ({100 * label_yes / n_c:.1f}%).<br>"
             f"NICE clinic threshold (≥140/90): <b>{nice:,}</b> records ({100 * nice / n_c:.1f}%).<br>"
             f"So {label_yes - nice:,} ‘Yes’ records sit in the 130–139/80–89 band, which UK guidance would not label "
             "hypertensive on a clinic reading.")
    pp = cohort.groupby("Age_Group", observed=True)[["Pulse_Pressure_mmHg", "Mean_Arterial_Pressure_mmHg"]].median().round(1)
    pp.insert(0, "n", cohort.groupby("Age_Group", observed=True).size())
    st.markdown("**Derived BP measures by age group (median)**: descriptive physiology only")
    st.dataframe(pp.reset_index().rename(columns={"Age_Group": "Age group", "Pulse_Pressure_mmHg": "Pulse pressure (mmHg)",
                                                  "Mean_Arterial_Pressure_mmHg": "Mean arterial pressure (mmHg)"}),
                 hide_index=True)
    st.caption("Pulse pressure (SBP − DBP) usually widens with age as arteries stiffen. Mean arterial pressure = (SBP + 2×DBP)/3.")

# ------------------------------------------------------------------ adjusted associations
with tab_adjusted:
    model_table, info = get_main_model()
    st.markdown(
        f"Which associations **remain after accounting for each other**? Odds ratios come from one explanatory logistic "
        f"regression fitted to the whole dataset ({info['n_used']:,} complete records, {info['events']:,} labelled ‘Yes’). "
        "This tab ignores the sidebar filters, because refitting the model on small cohorts would be unstable. "
        "Blood pressure variables are excluded because they define the outcome.")
    st.plotly_chart(charts.forest_plot(model_table, "Adjusted odds ratios (95% CI)"))
    st.caption("Orange = odds clearly higher; blue = clearly lower; grey = interval crosses 1 (no clear association). "
               "Each OR is adjusted for every other variable shown.")
    note("How to read this",
         "An OR of 2 means the <i>odds</i> of the label are twice as high in that group as in the reference group, "
         "for records alike on all other variables. These are population associations in a cross-sectional dataset. "
         "They do not show cause and they are not individual risk estimates. "
         f"Model fit: McFadden pseudo-R² = {info['pseudo_r2']:.2f}.")
    with st.expander("Table of adjusted odds ratios"):
        shown = model_table[["label", "odds_ratio", "ci_low", "ci_high", "p_value"]].round(3)
        st.dataframe(shown.rename(columns={"label": "Term", "odds_ratio": "OR", "ci_low": "CI low", "ci_high": "CI high", "p_value": "p"}),
                     hide_index=True)
        st.download_button("Download odds ratios (CSV)", csv_bytes(shown), "hyperscope_adjusted_or.csv", "text/csv", key="dl_or")

    st.subheader("Missing-data impact")
    alcohol, imputed, attrs = get_sensitivity()
    st.markdown("Do the conclusions change if the missing alcohol answers are handled differently? Each row makes a "
                "different assumption about the 1,368 blank answers.")
    alc = alcohol[["scenario", "assumption", "n_analysed", "prev_heavy_pct", "heavy_vs_occasional_or", "or_ci_low", "or_ci_high", "trend_p"]].copy()
    alc.columns = ["Scenario", "Assumption", "n", "Heavy: prevalence %", "Heavy vs occasional OR*", "CI low", "CI high", "Trend p"]
    st.dataframe(alc.round(3), hide_index=True)
    st.caption("*OR adjusted for age and gender.")
    worst = alcohol.iloc[-1]
    note("What changes and what does not",
         f"Under realistic assumptions (A–C) heavy drinking is consistently associated with higher odds "
         f"(OR {alcohol['heavy_vs_occasional_or'].iloc[:3].min():.2f}–{alcohol['heavy_vs_occasional_or'].iloc[:3].max():.2f}). "
         f"Only the extreme assumption that every blank is a heavy drinker removes it (OR {worst['heavy_vs_occasional_or']:.2f}). "
         f"For the numeric gaps, refitting the full model with group-median imputation "
         f"(n = {attrs['n_imputed']:,} instead of {attrs['n_complete_case']:,}) changes every odds ratio by at most "
         f"{imputed['or_change_pct'].abs().max():.1f}%, so the complete-case results are robust to this choice.")
