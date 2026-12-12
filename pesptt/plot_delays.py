"""Delay plots from a robustness evaluation.

* time_distance_realisations: planned paths over the rolled-out horizon with
  the realised paths of every delay scenario drawn behind them (full horizon
  and a zoom on the most delayed period).
* delay_map: mean delay per line section and station, plus mean delay per
  line. Linear networks (every train runs along stations.csv order, km
  given) get a schematic lane map with one lane per line; other networks
  with lat/lon get a geographic map with sections aggregated over lines.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .plot_td import INK, MUTED, GRID, category_colors, _axes_stations

REAL_ORANGE = "#f47230"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def _base_line(s: pd.Series) -> pd.Series:
    return s.astype(str).str.rsplit("_h", n=1).str[0]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


# ------------------------------------------------------------------ time-distance
def time_distance_realisations(net, eventsH: pd.DataFrame, D: np.ndarray, T: int, path,
                               window: tuple | None = None, title: str = ""):
    """Planned paths (colour per train category) with all scenario realisations (orange)."""
    pos, ylabel = net.station_positions()
    rank = {e: i for seq in net.chains().values() for i, e in enumerate(seq)}
    colors = category_colors(net)
    t_end = float((eventsH["time"].to_numpy() + D.max(1)).max())
    if window is None:
        window = (0, np.ceil(t_end / 300) * 300)
    fig, ax = plt.subplots(figsize=(13, 6.2))
    real, planned = [], {c: [] for c in colors}
    ev = eventsH.assign(_r=eventsH["base_event_id"].map(rank))
    for lid, g in ev.groupby("line_id", sort=False):
        g = g.sort_values("_r")
        idx = g.index.to_numpy()
        y = np.array([pos[s] for s in g["station_abbr"]])
        t = g["time"].to_numpy(float)
        planned[net.category(lid)].append(np.c_[t, y])
        for s in range(D.shape[1]):
            real.append(np.c_[t + D[idx, s], y])
    ax.add_collection(LineCollection(real, colors=REAL_ORANGE, linewidths=1.0, alpha=0.35, zorder=1))
    for z, (cat, segs) in enumerate(planned.items()):
        ax.add_collection(LineCollection(segs, colors=colors[cat], linewidths=1.5, zorder=2 + z))
    _axes_stations(ax, net, pos, ylabel)
    ax.set_ylim(max(pos.values()) * 1.02 + 0.5, min(pos.values()) - 0.5)
    ax.set_xlim(*window)
    step = 300 if window[1] - window[0] <= 2 * T else 600
    xt = np.arange(window[0] - window[0] % step, window[1] + 1, step)
    ax.set_xticks(xt, [f"{int(x // 60)}" for x in xt])
    for p in range(int(window[1] // T) + 1):
        ax.axvline(p * T, color=MUTED, lw=0.8, ls=(0, (4, 4)), zorder=0)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("time (min); dashed lines = period boundaries")
    _style(ax)
    handles = [Line2D([], [], color=c, lw=2, label=f"planned, {k}") for k, c in colors.items()]
    handles.append(Line2D([], [], color=REAL_ORANGE, lw=2, alpha=0.6,
                          label=f"realised, {D.shape[1]} delay scenarios"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def most_delayed_period(eventsH, D, T) -> int:
    per = (eventsH["time"].to_numpy() // T).astype(int)
    return int(pd.Series(D.mean(1)).groupby(per).sum().idxmax())


# ------------------------------------------------------------------ tables
def delay_tables(eventsH: pd.DataFrame, processesH: pd.DataFrame, D: np.ndarray):
    """Mean delay (s, over scenarios and periods) per line section, station and line."""
    ev = eventsH.assign(line=_base_line(eventsH["line_id"]), delay=D.mean(1))
    run = processesH[processesH["process_type"] == "run"]
    e = ev.set_index("event_id")
    sec = pd.DataFrame({"line": e.loc[run["to_event_id"], "line"].to_numpy(),
                        "from": e.loc[run["from_event_id"], "station_abbr"].to_numpy(),
                        "to": e.loc[run["to_event_id"], "station_abbr"].to_numpy(),
                        "delay": e.loc[run["to_event_id"], "delay"].to_numpy()})
    sections = sec.groupby(["line", "from", "to"], sort=False)["delay"].mean().reset_index()
    stations = ev.groupby("station_abbr")["delay"].mean()
    lines = ev.groupby("line")["delay"].agg(["mean", "max"]).sort_values("mean")
    return sections, stations, lines


def _bars(axb, lines):
    y = np.arange(len(lines))
    axb.barh(y, lines["mean"], color="#2370cd", height=0.62)
    for i, m_ in enumerate(lines["mean"]):
        axb.text(m_ + lines["mean"].max() * 0.03, i, f"{m_:.1f} s", va="center", fontsize=8, color=INK)
    axb.set_yticks(y, lines.index)
    axb.set_xlabel("mean event delay (s)", color=MUTED)
    axb.set_title("Mean delay per line", loc="left", color=INK, fontsize=11)
    axb.grid(axis="x", color=GRID)
    axb.set_axisbelow(True)
    axb.set_xlim(0, max(lines["mean"].max(), 1e-9) * 1.3)
    _style(axb)


def _colorbar(fig, norm, label):
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ)
    cax = fig.add_axes([0.08, 0.08, 0.30, 0.025])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label(label, color=MUTED, fontsize=8)


# ------------------------------------------------------------------ maps
def delay_map(net, eventsH, processesH, D, path, title: str = "", n_labels: int = 6):
    sections, stations, lines = delay_tables(eventsH, processesH, D)
    st = net.stations
    if net.is_linear() and st is not None and "km" in st and st["km"].notna().all():
        _lane_map(net, eventsH, sections, stations, lines, path, title, n_labels)
    elif st is not None and {"lat", "lon"} <= set(st) and st[["lat", "lon"]].notna().all().all():
        _geo_map(net, sections, stations, lines, path, title, n_labels)
    else:
        fig, axb = plt.subplots(figsize=(6, 0.4 * len(lines) + 1.5))
        _bars(axb, lines)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return sections, stations, lines


def _lane_map(net, eventsH, sections, stations, lines, path, title, n_labels):
    x = dict(zip(net.stations["station_abbr"], net.stations["km"]))
    dir_of = (eventsH.assign(line=_base_line(eventsH["line_id"]))
              .groupby("line")["direction"].first())
    up = sorted(l for l in dir_of.index if dir_of[l] == 1)
    down = sorted(l for l in dir_of.index if dir_of[l] != 1)
    lane_y = {l: 1.0 + i for i, l in enumerate(reversed(up))}
    lane_y |= {l: -1.0 - i for i, l in enumerate(down)}
    vmax = max(sections["delay"].max(), stations.max(), 1e-9)
    norm = Normalize(0, vmax)
    fig = plt.figure(figsize=(14, max(4.5, 0.45 * len(lane_y) + 2.8)))
    ax = fig.add_axes([0.08, 0.17, 0.62, 0.70])
    axb = fig.add_axes([0.78, 0.17, 0.19, 0.62])
    segs = [[(x[r["from"]], lane_y[r["line"]]), (x[r["to"]], lane_y[r["line"]])] for _, r in sections.iterrows()]
    ax.add_collection(LineCollection(segs, colors=[SEQ(norm(d)) for d in sections["delay"]],
                                     linewidths=9, capstyle="butt", zorder=2))
    for xs in x.values():
        ax.axvline(xs, color="white", lw=2, zorder=3)        # 2px gap between sections
        ax.axvline(xs, color=GRID, lw=0.8, zorder=1)
    for _, r in sections.nlargest(n_labels, "delay").iterrows():
        ax.text((x[r["from"]] + x[r["to"]]) / 2, lane_y[r["line"]] + 0.36, f"{r['delay']:.0f} s",
                ha="center", va="bottom", fontsize=7.5, color=INK, zorder=5)
    for s, xs in x.items():
        c = stations.get(s, np.nan)
        ax.scatter(xs, 0, s=230, color=SEQ(norm(c)) if np.isfinite(c) else "white",
                   edgecolor=INK, linewidth=1.2, zorder=4)
        ax.text(xs, len(up) + 0.9, s, ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
        ax.text(xs, -len(down) - 0.9, f"{c:.0f} s" if np.isfinite(c) else "", ha="center",
                va="top", fontsize=8, color=MUTED)
    for l, y in lane_y.items():
        ax.text(-0.02 * max(x.values()), y, f"{l} {'→' if dir_of[l] == 1 else '←'}", ha="right",
                va="center", fontsize=8.5, color=INK)
    ax.text(-0.02 * max(x.values()), 0, "stations", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(-0.01 * max(x.values()), max(x.values()) * 1.015)
    ax.set_ylim(-len(down) - 1.6, len(up) + 1.6)
    ax.axis("off")
    ax.set_title(title or "Mean delay per line section and station", loc="left", color=INK,
                 fontsize=11, pad=14)
    _colorbar(fig, norm, "mean delay at section arrival / at station (s), over all scenarios and periods")
    fig.text(0.42, 0.085, f"Stations placed by distance along the line ({max(x.values()):.0f} km). "
             f"Labels: the {n_labels} most delayed sections.", fontsize=7.5, color=MUTED, va="center")
    _bars(axb, lines)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _geo_map(net, sections, stations, lines, path, title, n_labels):
    st = net.stations.set_index("station_abbr")
    lat0 = st["lat"].mean()
    xy = {s: np.array([r["lon"] * np.cos(np.radians(lat0)), r["lat"]]) for s, r in st.iterrows()}
    sec = sections.assign(key=[tuple(sorted(p)) for p in zip(sections["from"], sections["to"])])
    agg = sec.groupby("key")["delay"].mean()
    vmax = max(agg.max(), stations.max(), 1e-9)
    norm = Normalize(0, vmax)
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_axes([0.03, 0.15, 0.66, 0.75])
    axb = fig.add_axes([0.77, 0.15, 0.20, 0.70])
    segs = [[xy[a], xy[b]] for a, b in agg.index]
    ax.add_collection(LineCollection(segs, colors=[SEQ(norm(d)) for d in agg], linewidths=6,
                                     capstyle="round", zorder=2))
    for (a, b), d in agg.nlargest(n_labels).items():
        m = (xy[a] + xy[b]) / 2
        ax.annotate(f"{d:.0f} s", m, xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK, zorder=5)
    for s, p in xy.items():
        c = stations.get(s, np.nan)
        ax.scatter(*p, s=110, color=SEQ(norm(c)) if np.isfinite(c) else "white",
                   edgecolor=INK, linewidth=1, zorder=4)
        ax.annotate(s, p, xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7.5,
                    color=MUTED, zorder=5)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.axis("off")
    ax.set_title(title or "Mean delay per section (all lines) and station", loc="left", color=INK, fontsize=11)
    _colorbar(fig, norm, "mean delay at section arrival / at station (s)")
    _bars(axb, lines)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def all_delay_plots(rob: dict, net, T: int, out: Path, label: str = ""):
    evH, prH, D = rob["eventsH"], rob["processesH"], rob["eventDelays"]
    H = rob.get("H")
    time_distance_realisations(net, evH, D, T, out / "td_delays_full.png",
                               title=f"{label}planned vs realised train paths: trains of {H} periods "
                                     f"of {T // 60} min (later trips run into the next periods)")
    p = most_delayed_period(evH, D, T)
    time_distance_realisations(net, evH, D, T, out / "td_delays_zoom.png", window=(p * T, (p + 1) * T),
                               title=f"{label}zoom on period {p + 1} (largest total delay)")
    sections, stations, lines = delay_map(net, evH, prH, D, out / "delay_map.png",
                                          title=f"{label}mean delay per line section and station")
    sections.to_csv(out / "delay_sections.csv", index=False)
    stations.rename("mean_delay").to_csv(out / "delay_stations.csv")
    lines.to_csv(out / "delay_lines.csv")
