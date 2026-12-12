"""Roll a periodic timetable out over H periods (for delay propagation).

Generic method (default): every train gets absolute times by following its
run/dwell/thru processes with their scheduled durations, starting from its
first event's periodic time. Every process copy (i in period h) then goes to
the copy of j whose absolute time is exactly t_i + scheddur, i.e. period
h + (A_i + x - A_j) / T. Copies that would fall outside 1..H are dropped.
This needs only the solved timetable, not the row order of the data.

matlab_compat=True reproduces multiplyEAG_v2.m, including its deletion of
valid headway/turnaround arcs that start in period H-1 (needed to use the
position-indexed legacy disturbance scenarios).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .network import CHAIN_TYPES


def absolute_times(events: pd.DataFrame, processes: pd.DataFrame) -> pd.Series:
    """Unwrapped times within the first copy: trains follow their scheduled durations."""
    v = events.set_index("event_id")["time"].astype(float)
    ch = processes[processes["process_type"].isin(CHAIN_TYPES)]
    nxt = {i: (j, x) for i, j, x in zip(ch["from_event_id"], ch["to_event_id"], ch["scheddur"])}
    has_pred = set(ch["to_event_id"])
    A = v.copy()
    for e in v.index:
        if e in has_pred:
            continue
        q = deque([e])
        while q:
            i = q.popleft()
            if i in nxt:
                j, x = nxt[i]
                A[j] = A[i] + x
                q.append(j)
    return A


def rollout(events: pd.DataFrame, processes: pd.DataFrame, H: int, T: int,
            matlab_compat: bool = False):
    """Return (events_H, processes_H). Needs processes.scheddur (solved timetable).

    events_H: event_id 1..H*N, time = absolute scheduled time, period = copy 1..H
    index, base_event_id; line_id gets suffix _h<period>.
    processes_H: from/to are events_H ids; period, base_from, base_to identify
    the one-period process (used to attach keyed delay scenarios).
    """
    if matlab_compat:
        return _rollout_matlab(events, processes, H, T)
    ev = events.reset_index(drop=True)
    N = len(ev)
    pos = pd.Series(np.arange(N), index=ev["event_id"])
    A = absolute_times(ev, processes).to_numpy()

    evH = pd.concat([ev.assign(line_id=ev["line_id"].astype(str) + f"_h{h}",
                               time=A + T * (h - 1), period=h, base_event_id=ev["event_id"])
                     for h in range(1, H + 1)], ignore_index=True)
    evH["event_id"] = np.arange(1, H * N + 1)

    fi = pos.loc[processes["from_event_id"]].to_numpy()
    tj = pos.loc[processes["to_event_id"]].to_numpy()
    x = processes["scheddur"].to_numpy(float)
    shift = (A[fi] + x - A[tj]) / T
    if not np.allclose(shift, np.round(shift)):
        bad = np.flatnonzero(~np.isclose(shift, np.round(shift)))[:5]
        raise ValueError(f"scheddur inconsistent with event times for processes {bad.tolist()}")
    shift = np.round(shift).astype(int)
    parts = []
    for h in range(1, H + 1):
        tgt = h + shift
        ok = (tgt >= 1) & (tgt <= H)
        p = processes[ok].copy()
        p["from_event_id"] = fi[ok] + 1 + N * (h - 1)
        p["to_event_id"] = tj[ok] + 1 + N * (tgt[ok] - 1)
        p["period"] = h
        p["base_from"] = processes.loc[ok, "from_event_id"].to_numpy()
        p["base_to"] = processes.loc[ok, "to_event_id"].to_numpy()
        parts.append(p)
    prH = pd.concat(parts, ignore_index=True)
    return evH, prH


def _rollout_matlab(events, processes, H, T):
    """Exact port of multiplyEAG_v2.m (event ids must be 1..N in row order)."""
    ev = events.reset_index(drop=True).copy()
    N = len(ev)
    if not (ev["event_id"].to_numpy() == np.arange(1, N + 1)).all():
        raise ValueError("matlab_compat rollout needs event_id = 1..N in row order")
    t = ev["time"].to_numpy(float)
    line = ev["line_id"].to_numpy()
    for i in range(1, N):
        if line[i] == line[i - 1] and t[i] < t[i - 1]:
            t[i] += T
            if t[i] < t[i - 1]:
                t[i] += T
    ev["time"] = t
    evH = pd.concat([ev.assign(line_id=ev["line_id"].astype(str) + f"_h{h}",
                               time=ev["time"] + T * (h - 1), period=h, base_event_id=ev["event_id"])
                     for h in range(1, H + 1)], ignore_index=True)
    evH["event_id"] = np.arange(1, H * N + 1)
    prH = pd.concat([processes.assign(from_event_id=processes["from_event_id"] + N * (h - 1),
                                      to_event_id=processes["to_event_id"] + N * (h - 1),
                                      period=h, base_from=processes["from_event_id"],
                                      base_to=processes["to_event_id"])
                     for h in range(1, H + 1)], ignore_index=True)
    tH = evH["time"].to_numpy(float)
    NH = H * N
    to = prH["to_event_id"].to_numpy().copy()
    fr = prH["from_event_id"].to_numpy()
    typ = prH["process_type"].to_numpy()
    keep = np.ones(len(prH), bool)
    for a in np.flatnonzero(np.isin(typ, ["infra", "connection", "turnaround"])):
        f, j = fr[a], to[a]
        if tH[f - 1] <= tH[j - 1]:
            continue
        new_to = j + N
        if new_to > NH:
            keep[a] = False
            continue
        while tH[f - 1] > tH[j - 1]:
            to[a] = new_to
            j += N
            new_to = j + N
            if new_to > NH:
                keep[a] = False
                break
    prH["to_event_id"] = to
    return evH, prH[keep].reset_index(drop=True)
