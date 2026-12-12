"""Time-distance diagram of a periodic timetable (port of plotTD.m).

Station positions and train categories come from the network
(stations.csv km column / [categories] in network.toml).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (dataviz skill), fixed order per category; orange is reserved
# for delay realisations in plot_delays
CAT_COLORS = ["#257de0", "#3d3d3d", "#00b894", "#6a4ce2", "#008a17", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def category_colors(net) -> dict:
    return {c: CAT_COLORS[i % len(CAT_COLORS)] for i, c in enumerate(net.category_order())}


def train_paths(net, events: pd.DataFrame, T: int):
    """(train_id, category, times unwrapped along the route, stations) per train."""
    e = events.set_index("event_id")
    for tid, seq in net.chains().items():
        t = e.loc[seq, "time"].to_numpy(float).copy()
        for i in range(1, len(t)):
            while t[i] < t[i - 1]:
                t[i] += T
        yield tid, net.category(tid), t, e.loc[seq, "station_abbr"].tolist()


def _axes_stations(ax, net, pos, ylabel):
    ticks = sorted(pos.items(), key=lambda kv: kv[1])
    ax.set_yticks([v for _, v in ticks], [k for k, _ in ticks])
    ax.invert_yaxis()
    ax.set_ylabel(ylabel)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_td(net, events: pd.DataFrame, T: int, path, periods=(-2, 3), n_periods: int | None = None,
            title: str = ""):
    """Basic pattern: every train repeated with period T, shown over max(2T, 3600 s)."""
    pos, ylabel = net.station_positions()
    xmax = n_periods * T if n_periods else max(2 * T, 3600)
    colors = category_colors(net)
    fig, ax = plt.subplots(figsize=(12, 6))
    for tid, cat, t, st in train_paths(net, events, T):
        y = [pos[s] for s in st]
        for p in range(periods[0], int(np.ceil(xmax / T)) + periods[1]):
            ax.plot(t + p * T, y, color=colors[cat], lw=1.6)
    _axes_stations(ax, net, pos, ylabel)
    ax.set_xlim(0, xmax)
    step = 300 if xmax <= 3600 else 600
    ax.set_xticks(np.arange(0, xmax + 1, step), [f"{x // 60}" for x in range(0, xmax + 1, step)])
    ax.grid(True, color=GRID)
    ax.set_xlabel("time (min)")
    handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in colors.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title(f"{title}time-distance diagram, {net.name}, T = {T} s", loc="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
