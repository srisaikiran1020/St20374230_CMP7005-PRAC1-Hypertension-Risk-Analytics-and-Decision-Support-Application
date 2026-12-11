# HyperScope — Clinical Hypertension Intelligence

**An interactive app and analysis of hypertension risk in population groups**
CMP7005 Programming for Data Analysis · PRAC1 · Cardiff Metropolitan University · 2026/27
Student ID: `st20374230` · Repository: <https://github.com/srisaikiran1020/St20374230_CMP7005-PRAC1-Hypertension-Risk-Analytics-and-Decision-Support-Application>

> **Clinical disclaimer.** HyperScope only describes patterns in the dataset we were given, for learning and group-level planning. It doesn't diagnose, predict or assess individual patients, recommend treatment, or replace clinical judgement or NICE guidance.

## Overview
For this project I analysed 5,000 anonymised patient records covering age, gender, lifestyle and some clinical measurements. The goal was to find out which groups of patients have the highest rate of hypertension in this dataset, and how confident we can be about each result. There are two parts:
1. **The analysis notebook** (`notebooks/CMP7005_PRAC1_Analysis.ipynb`). This is the main report. It goes through the research questions, understanding the data, preprocessing, the statistical analysis, what the results mean, and the conclusion.
2. **The Streamlit app** (`app.py`), aimed at GPs and practice nurses. It has a Data Overview section, an Interactive Visualisation section and a Methods & Limitations page.

### Research questions
- **RQ1:** How does hypertension change with age and gender, and are men still higher within each age group?
- **RQ2:** Are lifestyle factors linked to hypertension step by step, and do the links hold after adjustment?
- **RQ3:** How are body size, family history and blood test results linked to hypertension after adjustment?
- **RQ4:** Which combinations of lifestyle factors mark the most affected groups, and do the results change depending on how missing data is handled?
- **Questions that came up along the way:** what changes under the UK threshold (E1), why former smokers looked worse than current smokers (E2), and what the blank alcohol answers mean (E3).

### Main findings (more detail in the notebook)
- The hypertension label is exactly "SBP ≥130 or DBP ≥80", which is the US ACC/AHA threshold. Only 12.1% of records reach the UK NICE threshold of 140/90, compared with 35.0% labelled positive.
- Of the things people can change, salt and physical activity have the strongest links (adjusted OR 4.69 for very high salt and 2.18 for sedentary). Together they split people into groups with 8% and 69% prevalence.
- Age explains why former smokers looked worse, it was hiding the effect of stress, and it makes sleep look important when sleep mostly reflects stress.

## Technology
Python 3.12 · pandas · NumPy · SciPy · statsmodels · Plotly · Matplotlib · Streamlit · pytest · Jupyter. I didn't use any machine-learning prediction libraries.

## Project structure
```
HyperScope/
├── app.py                         # Starts the Streamlit app (page navigation)
├── views/                         # App pages: overview.py, explore.py, methods.py, shared.py
├── src/                           # All the analysis code (used by the notebook, app and tests)
│   ├── config.py                  # File paths, column names, clinical cut-offs, colours
│   ├── data_loader.py             # Loads the CSV and checks it hasn't changed
│   ├── validation.py              # Checks columns, types, categories, ranges, duplicates and the label
│   ├── preprocessing.py           # Handles missing data and sets up the categories
│   ├── features.py                # Clinical groups (age, BMI, waist, glucose, sleep), PP/MAP, UK units
│   ├── pipeline.py                # build_analysis_dataset(): runs all the steps above
│   ├── statistics.py              # Confidence intervals, tests, effect sizes, Mantel–Haenszel, logistic regression
│   ├── models.py                  # The planned logistic regression model
│   ├── cohorts.py                 # Filters, summaries and comparisons for patient groups
│   ├── sensitivity.py             # Missing-data scenarios
│   ├── charts.py                  # Plotly charts for the app
│   └── figures.py                 # Matplotlib figures for the notebook
├── notebooks/CMP7005_PRAC1_Analysis.ipynb
├── data/raw/hypertension_dataset_5000.csv   # The supplied data, unchanged (the tests check this)
├── tests/                         # 85 pytest tests, including Streamlit AppTest
├── assets/styles.css · .streamlit/config.toml
└── requirements.txt
```

## Installation
You'll need **Python 3.12** and Git.

**Windows (PowerShell)**
```powershell
git clone https://github.com/srisaikiran1020/St20374230_CMP7005-PRAC1-Hypertension-Risk-Analytics-and-Decision-Support-Application.git
cd St20374230_CMP7005-PRAC1-Hypertension-Risk-Analytics-and-Decision-Support-Application
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```bash
git clone https://github.com/srisaikiran1020/St20374230_CMP7005-PRAC1-Hypertension-Risk-Analytics-and-Decision-Support-Application.git
cd St20374230_CMP7005-PRAC1-Hypertension-Risk-Analytics-and-Decision-Support-Application
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run it
| What you want to do | Command |
|---|---|
| Start the app | `streamlit run app.py` (opens http://localhost:8501) |
| Open the notebook | `jupyter notebook notebooks/CMP7005_PRAC1_Analysis.ipynb` (or open it in VS Code) |
| Run the whole notebook again from the start | `jupyter nbconvert --to notebook --execute --inplace notebooks/CMP7005_PRAC1_Analysis.ipynb` |
| Run the tests | `python -m pytest -q` |

All the file paths are relative to the project folder, so you don't need to change any settings.

## Methodology
- I didn't remove any records or scale anything. Blank alcohol, salt and stress answers are kept as "Not recorded", and missing numbers are just left missing.
- The blood pressure columns are what define the outcome, so I only describe them. Using them as "risk factors" would be circular.
- The statistics I used are Wilson and Newcombe confidence intervals, χ² with Cramér's V, Cochran–Armitage trend tests, Welch/Mann–Whitney tests with Hedges' g, Mantel–Haenszel odds ratios within age groups, one planned logistic regression, Benjamini–Hochberg FDR correction, and some checks on how missing data affects the results.

The notebook explains each method, includes the data dictionary and gives the reason behind every decision.

## Limitations
- The label comes from a single reading and a US threshold, so it isn't a NICE diagnosis.
- We don't know where the data comes from, and it's probably simulated.
- Everything is from one point in time, so it shows links, not causes.
- The lifestyle answers are self-reported and the categories aren't defined.
- There's no data on medication, ethnicity or deprivation.
- The missing alcohol answers aren't missing at random.

## Acknowledgements
- The dataset was supplied by the module team (CMP7005, Cardiff Metropolitan University).

## References
The full reference list is at the end of the jupyter notebook.
