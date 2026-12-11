"""Methods & Limitations: how the numbers were produced and how far they can be trusted."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from views.shared import apply_style, disclaimer

apply_style()
st.title("Methods & Limitations")
st.caption("How the figures in this app were produced. Every number is calculated live from the supplied file by the "
           "same code that produced the analysis notebook.")
disclaimer()

st.subheader("Pipeline")
st.markdown(
    "1. **Load** the supplied CSV unchanged (its SHA-256 checksum is verified in the test suite).\n"
    "2. **Validate**: check the schema, data types, category spellings, plausible physiological ranges, duplicates, and "
    "that systolic exceeds diastolic.\n"
    "3. **Preprocess**: order the categories clinically, keep blank categorical answers as *Not recorded*, and leave numeric "
    "gaps missing. No scaling or normalisation; no records removed.\n"
    "4. **Engineer features** with published cut-offs (table below).\n"
    "5. **Analyse**: Wilson confidence intervals, chi-square and trend tests, effect sizes, age-stratified "
    "Mantel–Haenszel odds ratios, and one explanatory logistic regression, all with false-discovery-rate control "
    "across related tests."
)

st.subheader("Engineered features")
features = pd.DataFrame([
    ("Age group", "18–39, 40–59, 60–79, 80+", "40: NHS Health Check eligibility; 80: NICE NG136 age split for BP targets"),
    ("BMI category", "<18.5, 18.5–24.9, 25–29.9, 30–34.9, 35–39.9, ≥40 kg/m²", "WHO adult classification"),
    ("Waist risk", "Men ≥94 / ≥102 cm; women ≥80 / ≥88 cm", "WHO (2011) sex-specific thresholds"),
    ("Fasting glucose category", "<100, 100–125, ≥126 mg/dL", "ADA diagnostic categories (UK practice uses HbA1c)"),
    ("Sleep duration", "<6, 6–6.9, 7–9, >9 h", "7–9 h recommended for adults (Hirshkowitz et al., 2015)"),
    ("Pulse pressure, MAP", "SBP − DBP; (SBP + 2·DBP)/3", "Descriptive only: derived from the outcome-defining readings"),
    ("NICE clinic threshold", "SBP ≥140 or DBP ≥90", "Threshold comparison only, not a diagnosis"),
    ("UK units", "glucose & cholesterol mmol/L, creatinine µmol/L", "Display conversions for UK clinicians"),
], columns=["Feature", "Definition", "Source / purpose"])
st.dataframe(features, hide_index=True)
st.caption("No composite ‘risk score’ was created: none can be validated on this dataset.")

st.subheader("Statistical methods")
st.markdown(
    "- **Prevalence uncertainty**: Wilson score 95% interval; differences between cohorts use Newcombe's hybrid score interval.\n"
    "- **Group comparisons**: Pearson χ² with Cramér's V; Cochran–Armitage test for ordered categories; Welch's t and "
    "Mann–Whitney U with Hedges' g and Cliff's δ for measurements.\n"
    "- **Confounding**: age-stratified Mantel–Haenszel odds ratios with the Breslow–Day test for homogeneity.\n"
    "- **Adjusted associations**: one pre-specified logistic regression (complete cases), reported as odds ratios per "
    "clinically meaningful unit. It is used to *describe* associations, never to predict for individuals.\n"
    "- **Multiplicity**: Benjamini–Hochberg false-discovery-rate adjustment across each family of tests.\n"
    "- **Sensitivity**: four alcohol missing-data scenarios; complete-case vs group-median imputation for numeric gaps."
)

st.subheader("Limitations")
st.markdown(
    "- The label reflects a **single reading against a US threshold**, not a confirmed diagnosis.\n"
    "- **Provenance is unverified**, and several features suggest simulated data. Results describe this dataset only.\n"
    "- **Cross-sectional data**: associations do not establish cause. Reverse causation is plausible for creatinine "
    "and physical activity.\n"
    "- **Lifestyle categories are self-reported and undefined**, and **medication use is not recorded**.\n"
    "- **Residual confounding** remains possible for unmeasured factors (e.g. ethnicity, deprivation, diet).\n"
    "- **Small subgroups** (e.g. age 80+, BMI ≥40) give imprecise estimates. The app flags groups with fewer than 30 records."
)

st.subheader("Key references")
st.markdown(
    "- NICE (2019, updated 2023) *Hypertension in adults: diagnosis and management* (NG136).\n"
    "- Whelton, P.K. et al. (2018) 2017 ACC/AHA … guideline for the prevention, detection, evaluation, and management "
    "of high blood pressure in adults. *Hypertension*, 71(6), e13–e115.\n"
    "- World Health Organization (2011) *Waist circumference and waist–hip ratio: report of a WHO expert consultation*.\n"
    "- Hirshkowitz, M. et al. (2015) National Sleep Foundation's sleep time duration recommendations. *Sleep Health*, 1(1), 40–43.\n"
    "- Wilson, E.B. (1927); Newcombe, R.G. (1998); Mantel, N. and Haenszel, W. (1959); Benjamini, Y. and Hochberg, Y. (1995).\n\n"
    "The full Harvard reference list is in the analysis notebook."
)
