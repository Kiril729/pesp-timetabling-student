"""Delay propagation on an (aperiodic, rolled-out) event-activity graph.

Port of delayPropagation_v2.m. The MATLAB version solves, per scenario,
    min  sum_i (v_i - t_i)
    s.t. v_j - v_i >= mindur_a + R_a   for every process a=(i,j)
         v_i >= t_i
with YALMIP + Gurobi. Two equivalent solvers are given here:

* propagate_lp:  the same LP, solved with HiGHS (faithful port);
* propagate_fast: earliest-time propagation in topological order,
  v_j = max(t_j, max_{a=(i,j)} v_i + mindur_a + R_a).
  For an acyclic graph this is the unique componentwise-minimal feasible
  v, hence also the LP optimum, and it runs in O(#processes).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import highspy
import scipy.sparse as sp
from collections import deque


def _arrays(events: pd.DataFrame, processes: pd.DataFrame):
    ids = events["event_id"].to_numpy()
    pos = {e: k for k, e in enumerate(ids)}
    fr = np.array([pos[e] for e in processes["from_event_id"]])
    to = np.array([pos[e] for e in processes["to_event_id"]])
    return events["time"].to_numpy(float), fr, to, processes["mindur"].to_numpy(float)


def propagate_lp(events, processes, delay):
    """Faithful port of the YALMIP model, solved with HiGHS."""
    t, fr, to, mind = _arrays(events, processes)
    n, m = len(t), len(fr)
    rows = np.repeat(np.arange(m), 2)
    cols = np.column_stack([to, fr]).ravel()
    vals = np.tile([1.0, -1.0], m)
    A = sp.csc_matrix((vals, (rows, cols)), shape=(m, n))

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = np.ones(n)
    lp.offset_ = -t.sum()
    lp.col_lower_ = t                      # no realisation before schedule
    lp.col_upper_ = np.full(n, highspy.kHighsInf)
    lp.row_lower_ = mind + np.asarray(delay, float)
    lp.row_upper_ = np.full(m, highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    h.passModel(lp)
    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"delay propagation LP: {h.modelStatusToString(status)}")
    v = np.asarray(h.getSolution().col_value)
    return np.round(v)


def propagate_fast(events, processes, delay):
    """Earliest realised times by topological longest-path propagation."""
    t, fr, to, mind = _arrays(events, processes)
    n = len(t)
    w = mind + np.asarray(delay, float)
    out = [[] for _ in range(n)]
    indeg = np.zeros(n, int)
    for a, (i, j) in enumerate(zip(fr, to)):
        out[i].append(a)
        indeg[j] += 1
    v = t.copy()
    q = deque(np.flatnonzero(indeg == 0))
    seen = 0
    while q:
        i = q.popleft()
        seen += 1
        for a in out[i]:
            j = to[a]
            v[j] = max(v[j], v[i] + w[a])
            indeg[j] -= 1
            if indeg[j] == 0:
                q.append(j)
    if seen < n:
        raise ValueError("graph has a cycle; use propagate_lp "
                         "(a positive-length cycle makes the LP infeasible)")
    return v


def delay_statistics(events, processes, scenarios, H, method="fast"):
    """Run all scenarios; mirrors DelayOutput and Route of the MATLAB code.

    Returns (per_scenario DataFrame, per_route DataFrame, event_delays array).
    """
    prop = propagate_fast if method == "fast" else propagate_lp
    t = events["time"].to_numpy(float)
    m = len(processes)
    rows, ev_delays = [], []
    warned = False
    for sc in scenarios:
        R = np.asarray(sc["R"], float)
        # MATLAB indexes delay(ii) for ii = 1..Nprocesses: extra entries are ignored
        # when R is shorter, MATLAB's try/catch prints 'wtf' and re-adds the
        # previous constraint, i.e. processes beyond len(R) are left out
        pr_sc = processes
        if len(R) < m:
            if not warned:
                warnings.warn(f"{m - len(R)} process(es) beyond len(R)={len(R)} are ignored "
                              "in delay propagation (as in delayPropagation_v2.m)")
                warned = True
            pr_sc = processes.iloc[:len(R)]
        R = R[:len(pr_sc)]
        v = prop(events, pr_sc, R)
        d = v - t
        ev_delays.append(d)
        init = R.sum()  # sum of the delays actually applied
        obj = round(d.sum())
        rows.append({"scenario": sc["id"], "initialDelay": init, "objval": obj,
                     "initialDelayPerPeriod": round(init / H), "objvalPerPeriod": round(obj / H),
                     "unrecoveredDelay": obj - init})
    D = np.column_stack(ev_delays)
    # route = line without the period suffix (_h<k>); MATLAB cut 3 characters
    route = events["line_id"].astype(str).str.rsplit("_h", n=1).str[0]
    per_route = (pd.DataFrame({"route": route, "d": D.sum(1)})
                 .groupby("route")["d"].sum().div(len(scenarios)).round()
                 .sort_values(ascending=False).rename("totalDelay").reset_index())
    return pd.DataFrame(rows), per_route, D


def robustness_eval(events, processes, scenarios, T, H=4, matlab_compat=False,
                    method="fast", processes_basic=None):
    """Port of robustnessEval.m.

    Delays propagate over the timetable rolled out over H periods, with the
    *technical* minimum durations (processes.techdur from bounds.add_bounds;
    or processes_basic.mindur by row, as in MATLAB), so every second
    scheduled above that minimum is buffer that can absorb delay.
    RobustCost = mean over scenarios of the total event delay per period
    (MATLAB labels this "per hour"; with T = 1800 a period is 30 min).

    scenarios: list of dicts with a positional R (legacy .mat, MATLAB
    behaviour) or a DataFrame from scenarios.generate/load (keyed by process).
    """
    from .rollout import rollout
    pr = processes[processes["process_type"] != "sync"].copy()
    if "techdur" in pr:
        pr["mindur"] = pr["techdur"]
    elif processes_basic is not None:
        nb = len(processes_basic)
        basic = pr.index < nb
        pr.loc[basic, "mindur"] = processes_basic["mindur"].to_numpy()[pr.index[basic]]
    evH, prH = rollout(events, pr, H, T, matlab_compat=matlab_compat)
    if isinstance(scenarios, pd.DataFrame):      # keyed scenarios
        from .scenarios import to_scenarios
        scenarios = to_scenarios(scenarios, prH)
    per_sc, per_route, D = delay_statistics(evH, prH, scenarios, H, method=method)
    return {"RobustCost": round(per_sc["objvalPerPeriod"].mean()), "DelayOutput": per_sc,
            "Route": per_route, "H": H, "eventsH": evH, "processesH": prH, "eventDelays": D}
