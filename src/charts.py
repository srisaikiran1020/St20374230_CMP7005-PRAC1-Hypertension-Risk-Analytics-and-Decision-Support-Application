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


