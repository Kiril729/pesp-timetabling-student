"""Heatmaps for a two-parameter sweep: efficiency (total supplement) and robustness.

One sequential blue ramp per panel (light = low, dark = high), each cell
labelled with its value; infeasible or unsolved grid points are grey and
labelled, so no information is carried by colour alone.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK_ON_DARK, MUTED, EMPTY = "#1f1f1f", "#ffffff", "#6b6b6b", "#e6e6e6"

PANELS = [("supp_total", "Supplements: run + dwell + connection (s)", "lower = more efficient"),
          ("RobustCost", "RobustCost: mean delay per period (s)", "lower = more robust")]


def plot_sweep(df: pd.DataFrame, xkey: str, ykey: str, path):
    xs, ys = sorted(df[xkey].unique()), sorted(df[ykey].unique())
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6.2 * len(PANELS), 4.8))
    for ax, (col, title, hint) in zip(np.atleast_1d(axes), PANELS):
        Z = np.full((len(ys), len(xs)), np.nan)
        for _, r in df.iterrows():
            if col in r and pd.notna(r.get(col)):
                Z[ys.index(r[ykey]), xs.index(r[xkey])] = r[col]
        ax.set_facecolor(EMPTY)
        finite = Z[np.isfinite(Z)]
        vmin, vmax = (finite.min(), finite.max()) if finite.size else (0, 1)
        im = ax.imshow(np.ma.masked_invalid(Z), cmap=BLUE, vmin=vmin, vmax=vmax,
                       origin="lower", aspect="auto")
        for i in range(len(ys)):
            for j in range(len(xs)):
                z = Z[i, j]
                if np.isfinite(z):
                    dark = (z - vmin) / ((vmax - vmin) or 1) > 0.55
                    ax.text(j, i, f"{z:.0f}", ha="center", va="center", fontsize=9,
                            color=INK_ON_DARK if dark else INK)
                else:
                    ax.text(j, i, "infeasible", ha="center", va="center", fontsize=8, color=MUTED)
        # 2px surface gaps between cells
        ax.set_xticks(np.arange(len(xs) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(ys) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(len(xs)), [_fmt(x) for x in xs])
        ax.set_yticks(range(len(ys)), [_fmt(y) for y in ys])
        ax.set_xlabel(_label(xkey))
        ax.set_ylabel(_label(ykey))
        ax.set_title(f"{title}\n{hint}", fontsize=10, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(x) -> str:
    return f"{x:g}" if isinstance(x, (int, float, np.integer, np.floating)) else str(x)


def _label(key: str) -> str:
    return {"timetable.min_rt_supp": "minimum running time supplement (%)",
            "timetable.max_rt_supp": "maximum running time supplement (%)",
            "timetable.max_dwell_buffer": "maximum dwell buffer (s)",
            "timetable.T": "period T (s)",
            "solver.tie_break": "tie-break", "solver.random_seed": "solver random seed"}.get(key, key)
