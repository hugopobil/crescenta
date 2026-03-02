import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates

def fmt_compact(x, _pos=None):
    x = float(x)
    a = abs(x)
    if a >= 1e9: return f"{x/1e9:.1f}B"
    if a >= 1e6: return f"{x/1e6:.1f}M"
    if a >= 1e3: return f"{x/1e3:.1f}K"
    return f"{x:.0f}"

def base_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (8, 4),
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "font.size": 8,
    })

def finalize_time_axis(ax):
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return ax

def line_time_series(x, y, title, xlabel, ylabel, y_compact=False):
    base_style()
    fig, ax = plt.subplots()
    ax.plot(x, y, marker="o", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if y_compact:
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    finalize_time_axis(ax)
    fig.tight_layout()
    return fig

def bar_time_series(x, y, title, xlabel, ylabel, y_pct=False):
    base_style()
    fig, ax = plt.subplots()
    ax.bar(x, y)
    ax.axhline(0, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if y_pct:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    finalize_time_axis(ax)
    fig.tight_layout()
    return fig

def barh_series(values: pd.Series, title, xlabel):
    base_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    values.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_compact))
    fig.tight_layout()
    return fig

def stacked_area(pivot: pd.DataFrame, title, xlabel, ylabel):
    base_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot.plot.area(ax=ax, alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    finalize_time_axis(ax)
    fig.tight_layout()
    return fig

def pareto_curve(series: pd.Series, title):
    base_style()
    s = series.sort_values(ascending=False)
    cum = s.cumsum() / s.sum()
    x = np.arange(1, len(cum) + 1)

    # investors needed to reach 80%
    n80 = int((cum <= 0.8).sum() + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, cum.values, linewidth=2)
    ax.axhline(0.8, linestyle="--", linewidth=1)
    ax.axvline(n80, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Ranked investors (1 = largest)")
    ax.set_ylabel("Cumulative share")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    fig.tight_layout()
    return fig, n80

def heatmap_matrix(matrix: pd.DataFrame, title, xlabel, ylabel):
    base_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(matrix.values, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # ticks (limit to keep readable)
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([str(d.date()) for d in matrix.index])

    cols = matrix.columns
    step = max(1, len(cols)//12)
    ax.set_xticks(np.arange(0, len(cols), step))
    ax.set_xticklabels([str(cols[i].date()) for i in range(0, len(cols), step)],
                       rotation=45, ha="right")

    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02,
                 format=FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    fig.tight_layout()
    return fig