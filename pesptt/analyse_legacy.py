"""Analyse the legacy DisturbanceScenarios.mat and compare with the generator model.

    python3 -m pesptt.analyse_legacy      -> out/legacy_analysis/{report.md, delay_distribution.png}
"""
from math import exp
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .network import REPO, load_network
from .scenarios import load_legacy

ROOT = REPO
OUT = ROOT / "out" / "legacy_analysis"
INK, MUTED, BAR, MODEL = "#1f1f1f", "#6b6b6b", "#84b9f3", "#0e3d7e"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    net = load_network("den_haag_utrecht")
    mu, scs = load_legacy(net.legacy_scenarios)
    ev, pr = net.events, net.processes
    R = np.array([s["R"] for s in scs])                      # scenarios x positions
    n_sc, n_pos = R.shape
    active = (R > 0).any(0)
    x = R[:, active].ravel()                                  # values at ever-delayed positions

    # which process types sit at the active positions of period 1 (positions 1..137 = run/thru/dwell rows)
    h1 = pd.DataFrame({"type": pr["process_type"], "active": active[:len(pr)]})
    last = set(ev.groupby("line_id")["event_id"].max())
    h1["into_terminus"] = pr["to_event_id"].isin(last) & (pr["process_type"] == "run")
    tab = (h1.groupby(["type", "into_terminus"])["active"].agg(["sum", "count"])
           .rename(columns={"sum": "delayed", "count": "processes"}))

    # fit: round(Exp(mu)) pmf
    kmax = int(x.max())
    k = np.arange(0, kmax + 1)
    pmf = np.exp(-np.maximum(k - 0.5, 0) / mu) - np.exp(-(k + 0.5) / mu)
    obs = np.array([(x == v).mean() for v in k])

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(k, obs, width=0.8, color=BAR, label=f"legacy scenarios ({x.size} values)")
    ax.plot(k, pmf, color=MODEL, lw=2, marker="o", ms=4, label=f"model: round(Exp(mu = {mu:g} s))")
    ax.set_xlabel("primary delay on a delayed process (s)")
    ax.set_ylabel("share of values")
    ax.set_xlim(-0.8, min(kmax, 35) + 0.8)
    ax.grid(axis="y", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Legacy primary delays vs fitted model", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "delay_distribution.png", dpi=150)
    plt.close(fig)

    tot = R.sum(1)
    lines = [
        "# Legacy disturbance scenarios (DisturbanceScenarios.mat)",
        "",
        f"- {n_sc} scenarios, each a vector R of {n_pos} integer delays (s), `mu = {mu:g}`.",
        f"- Total primary delay per scenario: {tot.min():.0f}-{tot.max():.0f} s (mean {tot.mean():.0f}); "
        f"`initialDelay` = sum(R), `minDelay` = 0, `maxDelay` = max(R).",
        f"- Only {active.sum()} positions are ever non-zero, the same in every scenario "
        f"({active.sum() / 4:.0f} per period over 4 periods).",
        f"- Values at those positions: mean {x.mean():.2f} s, P(0) = {(x == 0).mean():.3f}, "
        f"max {x.max():.0f} s. round(Exp({mu:g})) gives mean {mu:g}, P(0) = {1 - exp(-0.5 / mu):.3f}.",
        "- Delay size does not depend on the process length "
        "(correlation with minimum running time about 0).",
        "",
        "## Which processes are delayed (period 1, our process order)",
        "",
        tab.to_markdown(),
        "",
        "Run and thru processes are delayed; dwell, headway and turnaround are not; "
        "runs into a line's terminus are (almost) never delayed.",
        "",
        "## Indexing problem",
        "",
        "Period 2 starts at position 526, so the generator's graph had 525 processes per "
        "period (our CSV has 524: the generator's graph had one extra process, probably a "
        "connection). Later periods shift further because the rollout deletes arcs. As R "
        "is applied by position, the same R hits different processes for different "
        "timetables and networks.",
        "",
        "## Generator (delays.py)",
        "",
        "Same model, keyed by (period, from_event_id, to_event_id, process_type) of the "
        "one-period graph: every eligible run/thru process gets round(Exp(mu)) seconds "
        "in each period, independently. Parameters in [disturbances] of the config.",
        "",
        "![](delay_distribution.png)",
    ]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:9]))
    print(tab)
    print(f"written: {OUT.relative_to(ROOT)}/report.md, delay_distribution.png")


if __name__ == "__main__":
    main()
