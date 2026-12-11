"""Section 1 — Data Overview: what is this patient population like, and how far can the data be trusted?"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import charts
from src.config import COLOURS, display_name
from src.preprocessing import missingness_table, preprocessing_audit
from src.statistics import prevalence_table, wilson_ci
from src.validation import audit_label_derivation
from views.shared import apply_style, csv_bytes, disclaimer, fmt_pct, get_data, get_raw, kpi, note

apply_style()
data = get_data()
raw = get_raw()

st.title("Data Overview")
st.caption("What is our patient population like, and what should clinicians know before exploring patterns?")
disclaimer()

# ------------------------------------------------------------------ headline figures
n = len(data)
events = int(data["HTN"].sum())
p, lo, hi = wilson_ci(events, n)
nice_n = int(data["NICE_Clinic_Threshold"].sum())
female_pct = 100 * (data["Gender"].astype(str) == "Female").mean()

cols = st.columns(5)
with cols[0]:
    kpi("Records", f"{n:,}", "anonymised patients, one reading each")
with cols[1]:
    kpi("Hypertension label", fmt_pct(100 * p), f"95% CI {100 * lo:.1f}–{100 * hi:.1f}%")
with cols[2]:
    kpi("Label Yes / No", f"{events:,} / {n - events:,}", "dataset definition ≥130/80 mmHg")
with cols[3]:
    kpi("Median age", f"{data['Age'].median():.1f} y", f"IQR {data['Age'].quantile(.25):.1f}–{data['Age'].quantile(.75):.1f}; range {data['Age'].min():.0f}–{data['Age'].max():.0f}")
with cols[4]:
    kpi("Female", fmt_pct(female_pct), f"{(data['Gender'].astype(str) == 'Female').sum():,} female, {(data['Gender'].astype(str) == 'Male').sum():,} male")

st.write("")
left, right = st.columns([1.15, 1])
with left:
    note(
        "Important: how “hypertension” is defined in this dataset",
        f"The label is <b>Yes</b> whenever a single recorded reading is <b>≥130 systolic or ≥80 diastolic mmHg</b>. "
        f"This is the US ACC/AHA 2017 Stage 1 threshold, and it matches all {n:,} records exactly. "
        f"UK practice (NICE NG136) uses a clinic reading of <b>≥140/90 mmHg</b>, confirmed by ambulatory or home "
        f"monitoring. Only <b>{nice_n:,} records ({100 * nice_n / n:.1f}%)</b> reach 140/90. The other "
        f"<b>{events - nice_n:,} ({100 * (events - nice_n) / events:.1f}% of all ‘Yes’ labels)</b> fall between 130/80 and 140/90. "
        "Read every prevalence in this app as <i>“share of records meeting the dataset’s ≥130/80 definition”</i>, "
        "not as a UK diagnosis rate.",
    )
with right:
    lens = pd.DataFrame({
        "Definition": ["Dataset label (≥130/80, ACC/AHA)", "NICE clinic threshold (≥140/90)"],
        "Records": [events, nice_n],
    })
    lens["Prevalence"] = 100 * lens["Records"] / n
    fig = charts.go.Figure(charts.go.Bar(
        x=lens["Prevalence"], y=lens["Definition"], orientation="h", marker_color=[COLOURS["teal"], COLOURS["navy"]],
        text=[f"{v:.1f}%  ({r:,})" for v, r in zip(lens["Prevalence"], lens["Records"])], textposition="auto"))
    fig.update_xaxes(title="Share of all 5,000 records (%)", range=[0, 50])
    st.plotly_chart(charts._base_layout(fig, "Same readings, two thresholds", height=230))

st.divider()

# ------------------------------------------------------------------ population characteristics
st.subheader("Population characteristics")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(charts.age_histogram(data, f"Age distribution by gender (n = {n:,})"))
    st.caption("Adults aged 18–89 with a broad spread. Few records are aged 80+ (n = "
               f"{(data['Age_Group'] == '80+').sum()}), so estimates for that group are less precise.")
with c2:
    st.plotly_chart(charts.category_counts(data, "BP_Category", f"Recorded BP category (n = {n:,})", COLOURS["navy"]))
    st.caption("BP categories come straight from the recorded systolic/diastolic values. They define the "
               "hypertension label, so the app never treats them as risk factors.")

c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(charts.category_counts(data, "BMI_Category", f"BMI category, WHO bands (n = {n:,})"))
with c4:
    age_sex = prevalence_table(data, ["Age_Group", "Gender"])
    st.plotly_chart(charts.prevalence_bars(age_sex, "Age_Group", "Hypertension label by age group and gender",
                                           colour_by="Gender", reference_pct=100 * p))
st.caption("Prevalence of the label rises steeply with age, and is higher in men in every age group. "
           "Error bars are 95% confidence intervals and n is shown on each bar.")

# ------------------------------------------------------------------ clinical measurements
st.subheader("Clinical measurement summary")
measures = [
    ("BMI", "BMI", None), ("Waist_Circumference_cm", "Waist circumference", None),
    ("Systolic_BP_mmHg", "Systolic BP", None), ("Diastolic_BP_mmHg", "Diastolic BP", None),
    ("Fasting_Glucose_mg_dL", "Fasting glucose", "Glucose_mmol_L"),
    ("Cholesterol_mg_dL", "Total cholesterol", "Cholesterol_mmol_L"),
    ("Creatinine_mg_dL", "Creatinine", "Creatinine_umol_L"), ("Sleep_Hours", "Sleep", None),
]
rows = []
for column, label, uk in measures:
    series = data[column]
    row = {"Measure": display_name(column), "Records with value": f"{series.notna().sum():,}",
           "Median (IQR)": f"{series.median():.1f} ({series.quantile(.25):.1f}–{series.quantile(.75):.1f})",
           "Range": f"{series.min():g}–{series.max():g}"}
    if uk:
        uk_series = data[uk]
        row["UK units: median (IQR)"] = f"{uk_series.median():.1f} ({uk_series.quantile(.25):.1f}–{uk_series.quantile(.75):.1f}) {display_name(uk).split('(')[-1].rstrip(')')}"
    else:
        row["UK units: median (IQR)"] = "same units"
    rows.append(row)
summary = pd.DataFrame(rows)
st.dataframe(summary, hide_index=True)
st.caption("Biomarkers were supplied in US units (mg/dL) and are converted for UK readers "
           "(glucose ÷ 18.016, cholesterol ÷ 38.67, creatinine × 88.4).")

st.divider()

# ------------------------------------------------------------------ data quality
st.subheader("Data quality and preprocessing")
q1, q2 = st.columns([1, 1.1])
with q1:
    missing = missingness_table(raw)
    st.plotly_chart(charts.missingness_bars(missing, "Missing values in the supplied file"))
with q2:
    audit = audit_label_derivation(raw)
    decisions = pd.DataFrame([
        ("Duplicates", "0 exact duplicate rows found; nothing removed."),
        ("Implausible values", "All values are within adult physiological limits; nothing removed."),
        ("Alcohol (27.4% blank)", "Kept as an explicit ‘Not recorded’ group. There is no ‘None’ option, so blanks may "
                                  "partly be non-drinkers. Not imputed; tested in four sensitivity scenarios."),
        ("Salt / stress (1–2% blank)", "‘Not recorded’ group; excluded from tests and the adjusted model."),
        ("Numeric gaps (2.7–3.6%)", "Left missing (available-case). Group-median imputation used only as a sensitivity check."),
        ("Scaling", "None: original clinical units are kept."),
        ("BP & BP category", f"Outcome-defining ({audit['category_mismatches']} mismatches with the ACC/AHA rule); "
                             "used for description only."),
    ], columns=["Issue", "Decision"])
    st.dataframe(decisions, hide_index=True)

with st.expander("Before / after preprocessing audit"):
    st.dataframe(preprocessing_audit(raw, data), hide_index=True)
    st.caption("Preprocessing added engineered columns, but it removed no records and changed no measured value.")
    st.download_button("Download data-quality summary (CSV)", csv_bytes(missing), "hyperscope_missingness.csv", "text/csv")

with st.expander("Dataset limitations: read before interpreting", expanded=False):
    st.markdown(
        "- **Single reading, US threshold.** The label is not a confirmed UK diagnosis (see above).\n"
        "- **Unknown provenance.** 90% of ages have decimals and the categories are perfectly clean, which fits simulated "
        "data. Findings describe *this dataset*, not the UK population.\n"
        "- **Cross-sectional.** Associations show co-occurrence, not cause. Some biomarkers (e.g. creatinine) may be "
        "consequences of raised BP rather than causes.\n"
        "- **Self-reported lifestyle categories** have no documented definitions (e.g. what counts as ‘High’ salt).\n"
        "- **No medication data.** Treated patients with controlled BP would be labelled ‘No’.\n"
        "- **Missing alcohol data are not random.** Blanks are commoner in women (31%) than men (23%)."
    )
