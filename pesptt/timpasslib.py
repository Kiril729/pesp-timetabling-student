"""TimPassLib instances (https://timpasslib.aalto.fi) as fixed-routing PESP.

An instance folder holds Config.csv (period_length, ean_change_penalty),
Events.csv (event_id; type; stop_id; line_id; line_direction;
line_freq_repetition), Activities.csv (activity_index; type; from_event;
to_event; lower_bound; upper_bound) and OD.csv (origin; destination; customers).
Activity types: drive, wait, change (passenger transfer), sync (spacing
between the runs of a line with frequency > 1), headway.

TimPassLib files contain no weights, so they must be chosen:

  --weights type        (default) a fixed weight per activity type, as for
                        our own networks: drive 1, wait 1, change 0, sync 0,
                        headway 0, i.e. minimise running and dwell supplements
                        without passengers. Change with --w change=1 etc.
  --weights passengers  route every OD demand once on a shortest path
                        (lower bounds + change penalty); weight = number of
                        passengers on the activity (PESPlib style).

    python3 -m pesptt.timpasslib                        # all instances
    python3 -m pesptt.timpasslib Hamburg --w change=1
    python3 -m pesptt.timpasslib grid --weights passengers
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .model import solve_arrays
from .network import NETWORKS

ROOT = NETWORKS / "timpasslib"
PASSENGER_TYPES = ("drive", "wait", "change")
TYPE_WEIGHTS = {"drive": 1.0, "wait": 1.0, "change": 0.0, "sync": 0.0, "headway": 0.0}


def _read(path, names) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", comment="#", header=None, names=names,
                     skipinitialspace=True, quotechar='"')
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip().str.strip('"')
    return df


def load(name_or_path) -> dict:
    d = Path(name_or_path)
    if not d.exists():
        d = ROOT / str(name_or_path)
    cfg = _read(d / "Config.csv", ["key", "value"])
    cfg = dict(zip(cfg["key"].str.strip(), cfg["value"].astype(str).str.strip().str.strip('"')))
    ev = _read(d / "Events.csv", ["event_id", "type", "stop_id", "line_id", "line_direction",
                                  "line_freq_repetition"])
    act = _read(d / "Activities.csv", ["activity", "type", "from_event", "to_event",
                                       "lower", "upper"])
    od = _read(d / "OD.csv", ["origin", "destination", "customers"])
    return {"name": d.name, "T": int(cfg["period_length"]),
            "change_penalty": float(cfg.get("ean_change_penalty", 0)),
            "events": ev, "activities": act, "od": od}


def passenger_weights(inst: dict) -> np.ndarray:
    """Passengers per activity after routing every OD pair on a shortest path."""
    ev, act, od = inst["events"], inst["activities"], inst["od"]
    n = len(ev)
    idx = pd.Series(np.arange(n), index=ev["event_id"])
    stops = np.unique(ev["stop_id"])
    s_idx = pd.Series(np.arange(len(stops)), index=stops)
    src0, snk0 = n, n + len(stops)                 # super source / sink per stop
    N = n + 2 * len(stops)

    use = act["type"].isin(PASSENGER_TYPES).to_numpy()
    fr = idx[act["from_event"]].to_numpy()
    to = idx[act["to_event"]].to_numpy()
    length = act["lower"].to_numpy(float) + np.where(act["type"] == "change",
                                                     inst["change_penalty"], 0.0)
    length = np.maximum(length, 1e-6)              # csgraph drops zero-weight edges
    dep = (ev["type"] == "departure").to_numpy()
    arr = (ev["type"] == "arrival").to_numpy()
    e_stop = s_idx[ev["stop_id"]].to_numpy()
    rows = np.concatenate([fr[use], src0 + e_stop[dep], np.flatnonzero(arr)])
    cols = np.concatenate([to[use], np.flatnonzero(dep), snk0 + e_stop[arr]])
    lens = np.concatenate([length[use], np.full(dep.sum(), 1e-6), np.full(arr.sum(), 1e-6)])
    G = sp.csr_matrix((lens, (rows, cols)), shape=(N, N))
    arc_of = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(fr, to)) if use[k]}

    w = np.zeros(len(act))
    unrouted = 0
    for o, grp in od[od["customers"] > 0].groupby("origin"):
        if o not in s_idx:
            unrouted += grp["customers"].sum()
            continue
        _, pred = dijkstra(G, indices=src0 + s_idx[o], return_predecessors=True)
        for dest, pax in zip(grp["destination"], grp["customers"]):
            if dest not in s_idx or pred[snk0 + s_idx[dest]] < 0:
                unrouted += pax
                continue
            j = pred[snk0 + s_idx[dest]]           # last arrival event
            while pred[j] < n and pred[j] >= 0:    # walk back to the first departure
                i = pred[j]
                w[arc_of[(int(i), int(j))]] += pax
                j = i
    if unrouted:
        print(f"  warning: {unrouted:.0f} passengers without a route")
    return w


def type_weights(inst: dict, overrides: dict | None = None) -> np.ndarray:
    tw = TYPE_WEIGHTS | (overrides or {})
    unknown = set(inst["activities"]["type"]) - set(tw)
    if unknown:
        raise ValueError(f"no weight for activity types {sorted(unknown)}; use --w type=value")
    return inst["activities"]["type"].map(tw).to_numpy(float)


def to_arrays(inst: dict, weights="type", overrides=None):
    """PESP arrays; weights = "type", "passengers" or an array."""
    ev, act = inst["events"], inst["activities"]
    idx = pd.Series(np.arange(len(ev)), index=ev["event_id"])
    if isinstance(weights, str):
        w = passenger_weights(inst) if weights == "passengers" else type_weights(inst, overrides)
    else:
        w = np.asarray(weights, float)
    return (len(ev), idx[act["from_event"]].to_numpy(), idx[act["to_event"]].to_numpy(),
            act["lower"].to_numpy(float), act["upper"].to_numpy(float), w, inst["T"])


def solve(name, time_limit=300.0, verbose=False, weights="type", overrides=None):
    inst = load(name)
    t = time.time()
    n, fr, to, l, u, w, T = to_arrays(inst, weights, overrides)
    res = solve_arrays(n, fr, to, l, u, w, T, fixed={0: 0.0}, time_limit=time_limit,
                       mip_gap=1e-6, verbose=verbose)
    return inst, res | {"weights": w, "routing_s": time.time() - t - res["runtime"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*", help="names in networks/timpasslib (default: all)")
    ap.add_argument("--time", type=float, default=300)
    ap.add_argument("--weights", choices=["type", "passengers"], default="type")
    ap.add_argument("--w", nargs="*", default=[], metavar="TYPE=VALUE",
                    help="weight per activity type (with --weights type)")
    a = ap.parse_args(argv)
    over = {k: float(v) for k, v in (x.split("=") for x in a.w)}
    names = a.instances or sorted(p.name for p in ROOT.iterdir() if (p / "Events.csv").exists())
    rows = []
    for nm in names:
        inst, r = solve(nm, a.time, weights=a.weights, overrides=over)
        rows.append({"instance": nm, "T": inst["T"], "events": len(inst["events"]),
                     "activities": len(inst["activities"]), "status": r["status"],
                     "objective": r["objective"], "bound": round(r["bound"], 1),
                     "gap_%": round(100 * r["gap"], 2), "cpu_s": round(r["runtime"], 1)})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
