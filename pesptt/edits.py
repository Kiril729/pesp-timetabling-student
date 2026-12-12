"""Network edits that change the event-activity network itself.

set_headways   new minimum headways (e.g. ETCS: shorter block sections)
add_train      add a train path (e.g. a freight train) with its running,
               dwell and pass-through processes, and headway processes to
               every other train using the same track section

Headway rule (reproduces all 384 headway processes of den_haag_utrecht):
two events of different lines get a pair of headway processes (both
directions, minimum h) if they are at the same station, refer to the same
far station (same track section and direction), and are both departures
(0-dep, 1-depthru; h = dep) or both arrivals (2-arrthru, 3-arr; h = arr).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .network import ARR_TYPES, DEP_TYPES


def _cls(event_type: pd.Series) -> pd.Series:
    return np.where(event_type.isin(DEP_TYPES), "dep",
                    np.where(event_type.isin(ARR_TYPES), "arr", ""))


def set_headways(events: pd.DataFrame, processes: pd.DataFrame,
                 dep: float = 0, arr: float = 0) -> pd.DataFrame:
    """Minimum duration of every headway (infra) process: `dep` between
    departures, `arr` between arrivals (0 = keep)."""
    pr = processes.copy()
    cls = pd.Series(_cls(events["event_type"]), index=events["event_id"])
    inf = pr["process_type"] == "infra"
    for name, h in (("dep", dep), ("arr", arr)):
        if h:
            sel = inf & (pr["from_event_id"].map(cls) == name)
            pr.loc[sel, "mindur"] = float(h)
            if "techdur" in pr:
                pr.loc[sel, "techdur"] = float(h)
    return pr


def headway_processes(events: pd.DataFrame, new_ids, dep: float, arr: float) -> pd.DataFrame:
    """Headway processes between the events `new_ids` and all events of other lines."""
    ev = events.assign(cls=_cls(events["event_type"]))
    new = ev[ev["event_id"].isin(set(new_ids))]
    rows = []
    for _, a in new.iterrows():
        m = ev[(ev["station_abbr"] == a["station_abbr"]) &
               (ev["farstation_abbr"] == a["farstation_abbr"]) &
               (ev["cls"] == a["cls"]) & (ev["line_id"] != a["line_id"])]
        h = dep if a["cls"] == "dep" else arr
        for b in m["event_id"]:
            if b in set(new_ids) and b < a["event_id"]:
                continue                                   # pair already added
            rows += [(a["event_id"], b, h), (b, a["event_id"], h)]
    return pd.DataFrame(rows, columns=["from_event_id", "to_event_id", "mindur"]).assign(
        scheddur=np.nan, maxdur=np.nan, process_type="infra")


def add_train(events: pd.DataFrame, processes: pd.DataFrame, spec: dict,
              dep: float, arr: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add one train run per period.

    spec: line      line id, e.g. "F1" (category from network.toml [categories])
          route     stations in order, e.g. ["Gd", "Gdg", "Wd", "Vtn", "Utt", "Ut"]
          run       technical running time per section (s), len(route) - 1 values
          stops     optional {station: minimum dwell (s)}; other intermediate
                    stations are passed without stopping
          direction optional, 1 or 2 (default 1)
    """
    line, route, run = spec["line"], list(spec["route"]), list(spec["run"])
    stops = dict(spec.get("stops", {}))
    if len(run) != len(route) - 1:
        raise ValueError(f"train {line}: {len(route)} stations need {len(route) - 1} running "
                         f"times, got {len(run)}")
    if line in set(events["line_id"]):
        raise ValueError(f"train {line}: line id already exists")
    known = set(events["station_abbr"])
    if set(route) - known:
        raise ValueError(f"train {line}: unknown stations {sorted(set(route) - known)}")
    if set(stops) - set(route[1:-1]):
        raise ValueError(f"train {line}: stops {sorted(set(stops) - set(route[1:-1]))} are not "
                         "intermediate stations of the route")

    nid = int(events["event_id"].max()) + 1
    ev_rows, pr_rows = [], []
    for s in range(len(route) - 1):
        a, b = route[s], route[s + 1]
        dep_type = "0-dep" if s == 0 or a in stops else "1-depthru"
        arr_type = "3-arr" if s == len(route) - 2 or b in stops else "2-arrthru"
        common = {"line_id": line, "hourlyrunno": 1, "direction": spec.get("direction", 1),
                  "segmentno": s + 1, "time": np.nan, "track": np.nan}
        ev_rows += [common | {"event_id": nid, "station_abbr": a, "farstation_abbr": b,
                              "event_type": dep_type},
                    common | {"event_id": nid + 1, "station_abbr": b, "farstation_abbr": a,
                              "event_type": arr_type}]
        pr_rows.append((nid, nid + 1, float(run[s]), "run"))
        if s < len(route) - 2:
            pr_rows.append((nid + 1, nid + 2, float(stops.get(b, 0)),
                            "dwell" if b in stops else "thru"))
        nid += 2
    new_ev = pd.DataFrame(ev_rows)[events.columns]
    ev = pd.concat([events, new_ev], ignore_index=True)
    new_pr = pd.DataFrame(pr_rows, columns=["from_event_id", "to_event_id", "mindur",
                                            "process_type"]).assign(scheddur=np.nan,
                                                                    maxdur=np.nan)
    hw = headway_processes(ev, new_ev["event_id"], dep, arr)
    pr = pd.concat([processes, new_pr[processes.columns.intersection(new_pr.columns)],
                    hw[processes.columns.intersection(hw.columns)]], ignore_index=True)
    _check_overtaking(ev, pr, new_ev, dep, arr)
    log = {"action": "train", "line": line, "route": "-".join(route),
           "events": len(new_ev), "processes": len(new_pr), "headways": len(hw),
           "note": spec.get("note", "")}
    return ev, pr, log


def _check_overtaking(ev, pr, new_ev, dep, arr):
    """Headways at both ends of a section only prevent overtaking on the
    section itself if the running times differ by less than dep + arr."""
    runs = pr[pr["process_type"] == "run"].merge(
        ev[["event_id", "line_id", "station_abbr", "farstation_abbr"]],
        left_on="from_event_id", right_on="event_id")
    runs["section"] = runs["station_abbr"] + "-" + runs["farstation_abbr"]
    mine = runs[runs["line_id"].isin(set(new_ev["line_id"]))]
    for _, r in mine.iterrows():
        other = runs[(runs["section"] == r["section"]) & (runs["line_id"] != r["line_id"])]
        diff = (other["mindur"] - r["mindur"]).abs()
        if (diff >= dep + arr).any():
            warnings.warn(f"{r['line_id']} on {r['section']}: running times differ by up to "
                          f"{diff.max():.0f} s >= {dep + arr:.0f} s; trains could overtake "
                          "within the section")
