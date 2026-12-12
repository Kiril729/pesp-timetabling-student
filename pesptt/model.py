"""PESP timetabling model.

Port of PESPsolve_2016.m (YALMIP + Gurobi -> HiGHS).

PESP model (as in PESPsolve_2016.m):
    min  sum_a w_type(a) * (v_j - v_i + k_a T - l_a)
    s.t. l_a <= v_j - v_i + k_a T <= u_a       for every process a = (i, j)
         u_a = 0               (= l_a)  for 'thru'
         u_a = min(T - l_a, maxdur_a)   for 'infra'
         u_a = maxdur_a                 otherwise
         0 <= v_i <= T-1,  v_first = 0,  k_a >= 0 integer
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import highspy
import scipy.sparse as sp

DEFAULT_WEIGHTS = {"run": 1.0, "dwell": 1.0, "infra": 0.0, "connection": 1.0, "turnaround": 0.0}


def upper_bounds(processes: pd.DataFrame, T: int) -> np.ndarray:
    typ = processes["process_type"].to_numpy()
    l = processes["mindur"].to_numpy(float)
    u = processes["maxdur"].to_numpy(float).copy()
    thru = typ == "thru"
    u[thru] = l[thru]                     # pass-through: fixed duration (0 in the corridor data)
    inf = typ == "infra"
    u[inf] = np.fmin(T - l[inf], u[inf])  # fmin: NaN maxdur -> T - l
    return u


def _highs(time_limit, mip_gap, verbose, threads, random_seed):
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(verbose))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_gap))
    if threads:
        h.setOptionValue("threads", int(threads))
    if random_seed is not None:
        h.setOptionValue("random_seed", int(random_seed))
    return h


def _lp(ncol, nrow, c, offset, clo, chi, rlo, rhi, r, cc, vv, integrality):
    A = sp.csc_matrix((vv, (r, cc)), shape=(nrow, ncol))
    A.sum_duplicates()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = ncol, nrow
    lp.col_cost_, lp.offset_ = c, offset
    lp.col_lower_, lp.col_upper_ = clo, chi
    lp.row_lower_, lp.row_upper_ = rlo, rhi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    lp.integrality_ = integrality
    return lp


def min_k(v, fr, to, l, T):
    """Smallest period offsets k making every tension v_j - v_i + kT >= l."""
    return np.ceil((l - (v[to] - v[fr])) / T)


def solve_arrays(n: int, fr, to, l, u, w, T: int, *, fixed: dict | None = None,
                 warm_v=None, buffer_mask=None, tie_break: str = "none",
                 tie_break_cap: float = 60.0, tie_break_tol: float = 0.0,
                 time_limit: float = 300.0, mip_gap: float = 1e-4, verbose: bool = False,
                 threads: int | None = None, random_seed: int | None = None) -> dict:
    """PESP MIP on arrays: events 0..n-1, activities (fr, to, l, u, w).

        min sum w (v_j - v_i + T k - l)   s.t.  l <= v_j - v_i + T k <= u,
        0 <= v <= T-1, k integer;  fixed = {event: time} pins event times.

    warm_v: event times of a known timetable used as MIP start.
    tie_break / buffer_mask: lexicographic second phase over the activities
    in buffer_mask (see solve_pesp). Returns status, v, k, objective, gap,
    bound, runtime (and tie_break_value).
    """
    fr, to = np.asarray(fr), np.asarray(to)
    l, u, w = (np.asarray(a, float) for a in (l, u, w))
    m = len(fr)
    rows = np.concatenate([np.arange(m), np.arange(m), np.arange(m)])
    cols = np.concatenate([to, fr, n + np.arange(m)])
    vals = np.concatenate([np.ones(m), -np.ones(m), np.full(m, float(T))])
    cost = np.zeros(n + m)
    np.add.at(cost, to, w)
    np.add.at(cost, fr, -w)
    cost[n:] = w * T
    k_lo = np.maximum(0, np.ceil((l - (T - 1)) / T))
    k_hi = np.floor((u + (T - 1)) / T)
    col_lo = np.concatenate([np.zeros(n), k_lo])
    col_hi = np.concatenate([np.full(n, T - 1.0), k_hi])
    for e, t in (fixed or {}).items():
        col_lo[e] = col_hi[e] = float(t)
    integ = [highspy.HighsVarType.kContinuous] * n + [highspy.HighsVarType.kInteger] * m
    opts = (time_limit, mip_gap, verbose, threads, random_seed)

    h = _highs(*opts)
    h.passModel(_lp(n + m, m, cost, -float(w @ l), col_lo, col_hi, l, u, rows, cols, vals, integ))
    if warm_v is not None:
        wv = np.asarray(warm_v, float)
        sol = highspy.HighsSolution()
        sol.col_value = list(np.concatenate([wv, min_k(wv, fr, to, l, T)]))
        h.setSolution(sol)
    h.run()
    info = h.getInfo()
    out = {"status": h.modelStatusToString(h.getModelStatus()), "runtime": h.getRunTime(),
           "gap": info.mip_gap, "bound": info.mip_dual_bound + 0.0}
    if info.primal_solution_status != 2:
        return out | {"v": None, "k": None, "objective": None}
    x = np.asarray(h.getSolution().col_value)

    if tie_break != "none":
        if tie_break not in ("headway_buffer", "max_min_headway"):
            raise ValueError(f"unknown tie_break '{tie_break}'")
        opt = float(cost @ x)
        inf = np.flatnonzero(buffer_mask if buffer_mask is not None else np.zeros(m, bool))
        nb = len(inf) if tie_break == "headway_buffer" else 1
        r_inf = m + np.arange(len(inf))            # v_j - v_i + T k_a - b >= l_a
        b_col = n + m + (np.arange(len(inf)) if nb > 1 else np.zeros(len(inf), int))
        rows2 = np.concatenate([rows, r_inf, r_inf, r_inf, r_inf, np.full(n + m, m + len(inf))])
        cols2 = np.concatenate([cols, to[inf], fr[inf], n + inf, b_col, np.arange(n + m)])
        vals2 = np.concatenate([vals, np.ones(len(inf)), -np.ones(len(inf)),
                                np.full(len(inf), float(T)), -np.ones(len(inf)), cost])
        rlo2 = np.concatenate([l, l[inf], [-highspy.kHighsInf]])
        rhi2 = np.concatenate([u, np.full(len(inf), highspy.kHighsInf), [opt + tie_break_tol + 1e-6]])
        h2 = _highs(*opts)
        h2.passModel(_lp(n + m + nb, m + len(inf) + 1,
                         np.concatenate([np.zeros(n + m), -np.ones(nb)]), 0.0,
                         np.concatenate([col_lo, np.zeros(nb)]),
                         np.concatenate([col_hi, np.full(nb, float(tie_break_cap))]),
                         rlo2, rhi2, rows2, cols2, vals2,
                         integ + [highspy.HighsVarType.kContinuous] * nb))
        slack = x[to[inf]] - x[fr[inf]] + T * x[n + inf] - l[inf]
        b0 = np.minimum(slack, tie_break_cap) if nb > 1 else [min(slack.min(initial=tie_break_cap), tie_break_cap)]
        sol = highspy.HighsSolution()
        sol.col_value = list(np.concatenate([x, b0]))
        h2.setSolution(sol)
        h2.run()
        info2 = h2.getInfo()
        out["runtime"] += h2.getRunTime()
        out["tie_break_status"] = h2.modelStatusToString(h2.getModelStatus())
        if info2.primal_solution_status == 2:
            x = np.asarray(h2.getSolution().col_value)[:n + m]
            out["tie_break_value"] = round(-float(info2.objective_function_value), 3)

    v = np.round(x[:n])
    k = np.round(x[n:n + m])
    tension = v[to] - v[fr] + k * T
    return out | {"v": v, "k": k, "objective": round(float(w @ (tension - l)), 6)}


def solve_pesp(events: pd.DataFrame, processes: pd.DataFrame, T: int,
               weights: dict | None = None, time_limit: float = 300.0,
               mip_gap: float = 1e-4, verbose: bool = False, threads: int | None = None,
               random_seed: int | None = None, tie_break: str = "none",
               tie_break_cap: float = 60.0, tie_break_tol: float = 0.0,
               warm_start: pd.DataFrame | None = None):
    """Solve the PESP of PESPsolve_2016.m with HiGHS.

    Tie-breaking (lexicographic second phase). The base objective often has
    many optimal timetables; the solver then returns an arbitrary one. With
    tie_break != "none" a second MIP keeps the base objective within
    tie_break_tol seconds of its optimum and then
      "headway_buffer": maximises sum_a min(headway slack_a, cap) over infra
                        arcs, i.e. spreads trains so that each headway has up
                        to `cap` seconds of buffer;
      "max_min_headway": maximises the smallest headway slack (capped at cap).
    (A small weight on infra does not work as tie-breaker: for each pair of
    trains the two headway slacks always sum to T - 2h, so their total is
    constant.)

    Returns a dict with status, objval, events (time = periodic times v),
    processes (scheddur = tension), k, gap, runtime and, with tie-breaking,
    tie_break_value.
    """
    w_by_type = {**DEFAULT_WEIGHTS, **(weights or {})}
    ids = events["event_id"].to_numpy()
    pos = {e: n for n, e in enumerate(ids)}
    fr = np.array([pos[e] for e in processes["from_event_id"]])
    to = np.array([pos[e] for e in processes["to_event_id"]])
    l = processes["mindur"].to_numpy(float)
    u = upper_bounds(processes, T)
    if np.isnan(u).any():
        bad = processes.loc[np.isnan(u), "process_type"].unique()
        raise ValueError(f"maxdur missing for types {list(bad)}; run add_bounds first")
    if (u < l).any():  # e.g. min_rt_supp > max_rt_supp: infeasible by construction
        bad = processes.loc[u < l, "process_type"].value_counts().to_dict()
        return {"status": f"Infeasible (maxdur < mindur: {bad})", "objval": None,
                "runtime": 0.0, "gap": float("nan"), "bound": float("nan")}
    typ = processes["process_type"].to_numpy()
    w = np.array([w_by_type.get(t, 0.0) for t in typ])
    warm = None
    if warm_start is not None:
        warm = warm_start.set_index("event_id")["time"].reindex(ids).to_numpy(float)
    r = solve_arrays(len(ids), fr, to, l, u, w, T, fixed={0: 0.0}, warm_v=warm,
                     buffer_mask=typ == "infra", tie_break=tie_break,
                     tie_break_cap=tie_break_cap, tie_break_tol=tie_break_tol,
                     time_limit=time_limit, mip_gap=mip_gap, verbose=verbose,
                     threads=threads, random_seed=random_seed)
    out = {k_: r[k_] for k_ in ("status", "runtime", "gap", "bound", "tie_break_status",
                                "tie_break_value") if k_ in r}
    if r["v"] is None:
        out["objval"] = None
        return out
    v, k = r["v"], r["k"]
    ev = events.copy()
    ev["time"] = v.astype(int)
    pr = processes.copy()
    pr["maxdur"] = u
    pr["scheddur"] = (v[to] - v[fr] + k * T).astype(int)
    out.update(objval=r["objective"], events=ev, processes=pr, k=k.astype(int))
    return out


def supplements(processes: pd.DataFrame, original_mindur: pd.Series | None = None) -> dict:
    """Total supplements per type (scheddur - mindur), as in PESPsolve_2016.m.

    For 'run', pass original_mindur (before add_maxdur's minRTsupp) to measure
    against the technical minimum running time.
    """
    out = {}
    for t, g in processes.groupby("process_type"):
        base = original_mindur.loc[g.index] if (t == "run" and original_mindur is not None) else g["mindur"]
        out[t] = float((g["scheddur"] - base).sum())
    return out
