"""Process bounds for the timetabling model (port of add_maxdur_v4.m).

The network's `mindur` is the technical minimum. add_bounds() keeps it in
`techdur` and sets the model bounds `mindur` (lower) and `maxdur` (upper).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _mround(x: float) -> float:
    """MATLAB round(): halves away from zero (numpy rounds half to even)."""
    return float(np.sign(x) * np.floor(abs(x) + 0.5))


def add_bounds(processes: pd.DataFrame, min_rt_supp: float, max_rt_supp: float,
               max_dwell_buffer: float, T: int, *, matlab_compat: bool = True) -> pd.DataFrame:
    """Bounds per process type (port of add_maxdur_v4.m).

      run:        [round(t*(1+min/100)), round(t*(1+max/100))], upper capped at T-1
      dwell:      [t, t + max_dwell_buffer]
      infra:      [t, T - t]           (headway in both directions)
      turnaround: [t, T - t]
      thru:       [t, t]
      connection, sync: unchanged (bounds given in the data)
    with t the technical minimum. A non-empty maxdur in the data for dwell,
    connection or sync processes is kept (it overrides the rule).

    matlab_compat=True reproduces two quirks of add_maxdur_v4.m (neither has
    an effect on the corridor data): the T-1 cap is tested on a running time
    with the supplement applied twice, and the loop stops at the first
    'connection' row.
    """
    pr = processes.copy()
    if "techdur" not in pr:
        pr["techdur"] = pr["mindur"]
    t0 = pr["techdur"].to_numpy(float)
    lo, hi = min_rt_supp / 100 + 1, max_rt_supp / 100 + 1
    mind, maxd = t0.copy(), pr["maxdur"].to_numpy(float).copy()
    typ = pr["process_type"].to_numpy()
    stop = len(pr)
    if matlab_compat:
        conn = np.flatnonzero(typ == "connection")
        if conn.size:
            stop = conn[0]
    for i in range(stop):
        t = typ[i]
        if t == "run":
            mind[i] = _mround(t0[i] * lo)
            maxd[i] = _mround(t0[i] * hi)
            test = _mround(mind[i] * hi) if matlab_compat else maxd[i]
            if test > T - 1:
                maxd[i] = T - 1
        elif t == "dwell":
            if np.isnan(maxd[i]):
                maxd[i] = mind[i] + max_dwell_buffer
        elif t in ("infra", "turnaround"):
            maxd[i] = T - mind[i]
        elif t in ("connection", "sync"):
            continue
        else:  # thru
            maxd[i] = mind[i]
    pr["mindur"], pr["maxdur"] = mind, maxd
    return pr


def add_process(processes: pd.DataFrame, from_event_id: int, to_event_id: int,
                mindur: float, maxdur: float, process_type: str) -> pd.DataFrame:
    """Append a process (sync, connection, ...) with its own bounds.

    Its technical minimum (used in delay propagation) is its mindur.
    """
    row = pd.DataFrame([{"from_event_id": int(from_event_id), "to_event_id": int(to_event_id),
                         "mindur": float(mindur), "scheddur": np.nan, "maxdur": float(maxdur),
                         "process_type": process_type, "techdur": float(mindur)}])
    return pd.concat([processes, row], ignore_index=True)
