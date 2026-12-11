"""Static matplotlib figures for the analysis notebook.

The app uses interactive Plotly charts (``charts.py``). The notebook uses static
figures so they render in any Jupyter viewer. Both draw their numbers from the same
``statistics`` functions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from src.config import COLOURS, GENDER_COLOURS, MIN_RELIABLE_N, display_name

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9CA3AF",
    "axes.labelcolor": COLOURS["navy"], "text.color": COLOURS["navy"], "xtick.color": "#374151", "ytick.color": "#374151",
})


#: Okabe-Ito colour-blind-safe series colours for non-gender groupings.
SERIES_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]


def prevalence_ax(ax: plt.Axes, table: pd.DataFrame, group: str, title: str, colour_by: str | None = None,
                  reference: float | None = None) -> plt.Axes:
    """Prevalence bars with Wilson 95% CI whiskers; n printed under each category; small groups hatched."""
    categories = list(dict.fromkeys(table[group].astype(str)))
    x = np.arange(len(categories))
    series = [(None, table)] if colour_by is None else list(table.groupby(colour_by, observed=True))
    width = 0.8 / len(series)
    for k, (name, data) in enumerate(series):
        pos = x[[categories.index(str(c)) for c in data[group]]] - 0.4 + width * (k + 0.5)
        colour = GENDER_COLOURS.get(str(name), SERIES_COLOURS[k % len(SERIES_COLOURS)] if name is not None else COLOURS["teal"])
        bars = ax.bar(pos, data["prevalence_pct"], width * 0.92, color=colour, label=None if name is None else str(name),
                      yerr=[data["prevalence_pct"] - data["ci_low_pct"], data["ci_high_pct"] - data["prevalence_pct"]],
                      error_kw={"elinewidth": 1, "capsize": 3, "ecolor": COLOURS["navy"]})
        for bar, n, p in zip(bars, data["n"], data["prevalence_pct"]):
            if n < MIN_RELIABLE_N:
                bar.set_hatch("///"); bar.set_alpha(0.5)
            ax.text(bar.get_x() + bar.get_width() / 2, 1.5, f"{p:.0f}%", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    labels = []
    for c in categories:
        rows = table[table[group].astype(str) == c]
        n_text = f"n={int(rows['n'].iloc[0]):,}" if colour_by is None else "\n".join(f"{str(r[colour_by])[0]} {int(r['n']):,}" for _, r in rows.iterrows())
        labels.append(f"{c}\n{n_text}")
    ax.set_xticks(x, labels, fontsize=8)
    if reference is not None:
        ax.axhline(reference, ls=":", color=COLOURS["grey"], lw=1)
        ax.text(x[-1] + 0.45, 97, f"dotted line = overall {reference:.1f}%", ha="right", va="top", fontsize=8, color=COLOURS["grey"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Hypertension label prevalence (%)")
    ax.set_xlabel(display_name(group))
    ax.set_title(title, loc="left")
    if colour_by:
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    return ax


def forest_ax(ax: plt.Axes, table: pd.DataFrame, title: str, label_col: str = "label") -> plt.Axes:
    """Forest plot of odds ratios on a log axis."""
    y = np.arange(len(table))[::-1]
    for yi, (_, row) in zip(y, table.iterrows()):
        colour = COLOURS["htn_yes"] if row["ci_low"] > 1 else COLOURS["htn_no"] if row["ci_high"] < 1 else COLOURS["grey"]
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=colour, lw=1.4)
        ax.plot(row["odds_ratio"], yi, "s", color=colour, ms=5)
        ax.text(1.02, yi, f"{row['odds_ratio']:.2f} ({row['ci_low']:.2f}–{row['ci_high']:.2f})",
                va="center", fontsize=8, transform=ax.get_yaxis_transform())
    ax.axvline(1, color=COLOURS["navy"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.3, 9)
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y, table[label_col], fontsize=8.5)
    ax.set_xlabel("Adjusted odds ratio (log scale)   ← lower odds | higher odds →")
    ax.set_title(title, loc="left")
    return ax


def heatmap_ax(ax: plt.Axes, table: pd.DataFrame, row: str, column: str, title: str) -> plt.Axes:
    """Two-way prevalence heatmap with prevalence and n annotated in every cell."""
    rows = [r for r in table[row].cat.categories if r in set(table[row])]
    cols = [c for c in table[column].cat.categories if c in set(table[column])]
    z = np.full((len(rows), len(cols)), np.nan)
    for _, rec in table.iterrows():
        z[rows.index(rec[row]), cols.index(rec[column])] = rec["prevalence_pct"]
    im = ax.imshow(z, cmap="BuGn", vmin=0, vmax=80, aspect="auto")
    for _, rec in table.iterrows():
        i, j = rows.index(rec[row]), cols.index(rec[column])
        ax.text(j, i, f"{rec['prevalence_pct']:.0f}%\nn={int(rec['n'])}", ha="center", va="center", fontsize=8.5,
                color="white" if rec["prevalence_pct"] > 50 else COLOURS["navy"])
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(display_name(column)); ax.set_ylabel(display_name(row))
    ax.set_title(title, loc="left")
    plt.colorbar(im, ax=ax, label="Prevalence (%)", shrink=0.85)
    return ax
