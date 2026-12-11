"""Plotly figure builders for the Streamlit app.

Every chart shows units, sample sizes and (where meaningful) 95% confidence
intervals, and uses colour-blind-safe colours with text labels, so meaning never
depends on colour alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import COLOURS, GENDER_COLOURS, HTN_COLOURS, MIN_RELIABLE_N, NICE_CLINIC, display_name

FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def _base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": COLOURS["navy"]}},
        font={"family": FONT, "size": 13, "color": COLOURS["navy"]},
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=height,
        margin={"l": 60, "r": 20, "t": 60, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1},
        hoverlabel={"bgcolor": "white", "font_size": 13},
    )
    fig.update_xaxes(showgrid=False, linecolor=COLOURS["grid"])
    fig.update_yaxes(gridcolor=COLOURS["grid"], zeroline=False)
    return fig


def prevalence_bars(table: pd.DataFrame, group: str, title: str, colour_by: str | None = None,
                    reference_pct: float | None = None, min_n: int = MIN_RELIABLE_N,
                    reference_label: str = "Whole dataset") -> go.Figure:
    """Bar chart of prevalence (%) per group with Wilson 95% CI error bars and n labels.

    ``table`` comes from :func:`src.statistics.prevalence_table`. Bars based on fewer
    than ``min_n`` records are hatched and faded so they are not over-read.
    """
    fig = go.Figure()
    series = [(None, table)] if colour_by is None else list(table.groupby(colour_by, observed=True))
    for name, data in series:
        colour = GENDER_COLOURS.get(str(name), COLOURS["teal"]) if name is not None else COLOURS["teal"]
        fig.add_bar(
            x=data[group].astype(str),
            y=data["prevalence_pct"],
            name=str(name) if name is not None else "Prevalence",
            marker={"color": colour,
                    "opacity": [0.45 if n < min_n else 1.0 for n in data["n"]],
                    "pattern": {"shape": ["/" if n < min_n else "" for n in data["n"]], "fgcolor": "white"}},
            error_y={"type": "data", "symmetric": False,
                     "array": data["ci_high_pct"] - data["prevalence_pct"],
                     "arrayminus": data["prevalence_pct"] - data["ci_low_pct"],
                     "color": COLOURS["navy"], "thickness": 1.2, "width": 4},
            text=[f"{p:.0f}%" for p in data["prevalence_pct"]],
            textposition="inside",
            insidetextanchor="end",
            textfont={"color": "white", "size": 12},
            constraintext="none",
            customdata=np.stack([data["n"], data["events"], data["ci_low_pct"], data["ci_high_pct"]], axis=-1),
            hovertemplate=("<b>%{x}</b><br>Prevalence %{y:.1f}% (95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f}%)"
                           "<br>%{customdata[1]:,} of %{customdata[0]:,} records<extra>" + (str(name) if name else "") + "</extra>"),
        )
    if reference_pct is not None:
        fig.add_hline(y=reference_pct, line_dash="dot", line_color=COLOURS["grey"],
                      annotation_text=f"{reference_label} {reference_pct:.1f}%", annotation_position="top left")
    fig.update_layout(barmode="group", showlegend=colour_by is not None)
    # Sample sizes are written under each category so they are always visible.
    categories = list(dict.fromkeys(table[group].astype(str)))
    ticktext = []
    for category in categories:
        rows = table[table[group].astype(str) == category]
        if colour_by is None:
            counts = f"n={int(rows['n'].iloc[0]):,}"
        else:
            counts = " · ".join(f"{str(r[colour_by])[0]} {int(r['n']):,}" for _, r in rows.iterrows())
        ticktext.append(f"{category}<br><span style='font-size:11px;color:#4B5563'>{counts}</span>")
    fig.update_xaxes(title=display_name(group), tickmode="array", tickvals=categories, ticktext=ticktext)
    fig.update_yaxes(title="Hypertension prevalence (%)", range=[0, max(100, float(table["ci_high_pct"].max()) + 5)])
    return _base_layout(fig, title)


def distribution_by_htn(frame: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Box plots (with mean marker) of a numeric variable by hypertension label."""
    fig = go.Figure()
    for label in ["No", "Yes"]:
        values = frame.loc[frame["Hypertension"].astype(str) == label, column].dropna()
        fig.add_box(
            y=values, name=f"Hypertension: {label}<br>(n={len(values):,})",
            marker_color=HTN_COLOURS[label], boxmean=True, boxpoints=False,
            hovertemplate="%{y}<extra></extra>",
        )
    fig.update_yaxes(title=display_name(column))
    fig.update_layout(showlegend=False)
    return _base_layout(fig, title)


def age_histogram(frame: pd.DataFrame, title: str) -> go.Figure:
    """Overlaid age histograms by gender (5-year bins)."""
    fig = go.Figure()
    for gender in ["Female", "Male"]:
        values = frame.loc[frame["Gender"].astype(str) == gender, "Age"]
        fig.add_histogram(x=values, name=f"{gender} (n={len(values):,})", marker_color=GENDER_COLOURS[gender],
                          opacity=0.9, xbins={"start": 15, "end": 95, "size": 5},
                          hovertemplate="Age %{x}<br>%{y} records<extra>" + gender + "</extra>")
    fig.update_layout(barmode="group", bargap=0.08)
    fig.update_xaxes(title="Age (years, 5-year bins)")
    fig.update_yaxes(title="Number of records")
    return _base_layout(fig, title, height=360)


def category_counts(frame: pd.DataFrame, column: str, title: str, colour: str | None = None) -> go.Figure:
    """Horizontal bar chart of record counts per category with percentage labels."""
    counts = frame[column].value_counts(sort=False)
    counts = counts[counts > 0]
    pct = 100 * counts / counts.sum()
    fig = go.Figure(go.Bar(
        y=counts.index.astype(str), x=counts.values, orientation="h",
        marker_color=colour or COLOURS["teal"],
        text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts.values, pct.values)], textposition="auto",
        hovertemplate="%{y}: %{x:,} records<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Number of records")
    return _base_layout(fig, title, height=80 + 45 * len(counts))


def missingness_bars(table: pd.DataFrame, title: str) -> go.Figure:
    """Missing-value percentage by variable (from :func:`src.preprocessing.missingness_table`)."""
    fig = go.Figure(go.Bar(
        y=[display_name(v) for v in table["variable"]], x=table["missing_pct"], orientation="h",
        marker_color=[COLOURS["warning"] if p > 10 else COLOURS["grey"] for p in table["missing_pct"]],
        text=[f"{m:,} ({p:.1f}%)" for m, p in zip(table["missing"], table["missing_pct"])], textposition="auto",
        hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Records with no value (%)")
    return _base_layout(fig, title, height=80 + 40 * len(table))


def bp_scatter(frame: pd.DataFrame, title: str, max_points: int = 5000) -> go.Figure:
    """Systolic vs diastolic BP coloured by dataset label, with ACC/AHA and NICE thresholds drawn."""
    data = frame.sample(n=min(max_points, len(frame)), random_state=7) if len(frame) > max_points else frame
    fig = go.Figure()
    for label, symbol in [("No", "circle"), ("Yes", "diamond")]:
        subset = data[data["Hypertension"].astype(str) == label]
        fig.add_scattergl(
            x=subset["Diastolic_BP_mmHg"], y=subset["Systolic_BP_mmHg"], mode="markers",
            name=f"Hypertension: {label} (n={len(subset):,})",
            marker={"color": HTN_COLOURS[label], "size": 5, "opacity": 0.45, "symbol": symbol},
            hovertemplate="SBP %{y} / DBP %{x} mmHg<extra>" + label + "</extra>",
        )
    for value, axis, text, dash in [(130, "y", "130 systolic: dataset threshold", "dash"),
                                     (80, "x", "80 diastolic", "dash"),
                                     (NICE_CLINIC[0], "y", "140 systolic: NICE clinic threshold", "dot"),
                                     (NICE_CLINIC[1], "x", "90 diastolic", "dot")]:
        if axis == "y":
            fig.add_hline(y=value, line_dash=dash, line_color=COLOURS["navy"], line_width=1,
                          annotation_text=text, annotation_position="top left")
        else:
            fig.add_vline(x=value, line_dash=dash, line_color=COLOURS["navy"], line_width=1,
                          annotation_text=text, annotation_position="bottom right")
    fig.update_xaxes(title="Diastolic BP (mmHg)")
    fig.update_yaxes(title="Systolic BP (mmHg)")
    return _base_layout(fig, title, height=500)


def prevalence_heatmap(table: pd.DataFrame, row: str, column: str, title: str) -> go.Figure:
    """Two-way prevalence heatmap; each cell shows prevalence and n, small cells are greyed out.

    ``table`` comes from :func:`src.cohorts.two_way_prevalence`.
    """
    rows = [r for r in table[row].cat.categories if r in set(table[row])] if hasattr(table[row], "cat") else sorted(table[row].unique())
    cols = [c for c in table[column].cat.categories if c in set(table[column])] if hasattr(table[column], "cat") else sorted(table[column].unique())
    z = np.full((len(rows), len(cols)), np.nan)
    text = np.full((len(rows), len(cols)), "", dtype=object)
    for _, rec in table.iterrows():
        i, j = rows.index(rec[row]), cols.index(rec[column])
        if rec["suppressed"]:
            text[i, j] = f"n={int(rec['n'])}<br>too few"
        else:
            z[i, j] = rec["prevalence_pct"]
            text[i, j] = f"{rec['prevalence_pct']:.0f}%<br>n={int(rec['n'])}"
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in cols], y=[str(r) for r in rows], text=text,
        colorscale=[[0, "#F0F9F8"], [0.4, "#5FB3A9"], [0.7, "#0F766E"], [1, "#0B3B37"]], zmin=0, zmax=100,
        colorbar={"title": "Prevalence (%)"}, hoverongaps=False,
        hovertemplate="%{y} × %{x}<br>%{text}<extra></extra>",
    ))
    # Cell labels as annotations so the text colour can switch for contrast on dark cells.
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if text[i, j]:
                dark = not np.isnan(z[i, j]) and z[i, j] >= 55
                fig.add_annotation(x=str(c), y=str(r), text=text[i, j], showarrow=False,
                                   font={"color": "white" if dark else COLOURS["navy"], "size": 12})
    fig.update_xaxes(title=display_name(column), side="bottom")
    fig.update_yaxes(title=display_name(row), autorange="reversed")
    fig.update_layout(plot_bgcolor="#E5E7EB")
    return _base_layout(fig, title, height=120 + 70 * len(rows))


def forest_plot(table: pd.DataFrame, title: str, label_col: str = "label") -> go.Figure:
    """Forest plot of odds ratios (log scale) with 95% CIs and a reference line at OR = 1."""
    data = table.iloc[::-1]
    significant = data["ci_low"] > 1
    protective = data["ci_high"] < 1
    colours = np.where(significant, COLOURS["htn_yes"], np.where(protective, COLOURS["htn_no"], COLOURS["grey"]))
    fig = go.Figure(go.Scatter(
        x=data["odds_ratio"], y=data[label_col], mode="markers",
        marker={"color": colours, "size": 9, "symbol": "square"},
        error_x={"type": "data", "symmetric": False, "array": data["ci_high"] - data["odds_ratio"],
                 "arrayminus": data["odds_ratio"] - data["ci_low"], "color": COLOURS["navy"], "thickness": 1.2},
        customdata=np.stack([data["ci_low"], data["ci_high"], data["p_value"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>OR %{x:.2f} (95% CI %{customdata[0]:.2f}–%{customdata[1]:.2f})<br>p = %{customdata[2]:.3g}<extra></extra>",
    ))
    fig.add_vline(x=1, line_color=COLOURS["navy"], line_width=1)
    fig.update_xaxes(type="log", title="Adjusted odds ratio (log scale; >1 = higher odds of the label)")
    fig.update_yaxes(title=None)
    return _base_layout(fig, title, height=110 + 28 * len(data))
