"""Large neighbourhood search (LNS) for PESP instances.

HiGHS does not find a feasible timetable for the PESPlib instances within
minutes, so the search works in two phases:

1. Greedy start: events are placed one by one (breadth-first), each at the
   time that violates the upper bounds of its already placed activities least.
2. Phase 1 (repair): LNS on the total upper-bound violation, with every
   activity made elastic (tension <= u + s, minimise sum s).
   Phase 2 (optimise): once the violation is 0, LNS on the PESP objective
   with hard bounds.
   Repeat: pick a connected region S of events (breadth-first ball around a
   random event, biased towards heavy activities), keep all other events at
   their current time, and solve the PESP restricted to the activities that
   touch S exactly with HiGHS. The current timetable is the MIP start, so a
   step never gets worse. Region size adapts: grow after a few steps without
   improvement, shrink when a sub-MIP does not finish.

    python3 -m pesptt.lns BL1 --time 300 --seed 1
    python3 -m pesptt.lns R1L1 --time 600 --out out/pesplib

Writes <out>/<instance>-<objective>.sol (PESPlib format) and a progress CSV.
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from .model import _highs, _lp, min_k, solve_arrays
import highspy
from .pesplib import PERIOD, best_solution_path, evaluate, load_instance, load_solution


class Problem:
    """PESP instance on arrays with events 0..n-1."""

    def __init__(self, inst: pd.DataFrame, T: int = PERIOD):
        ids = np.unique(np.concatenate([inst["from_event_id"], inst["to_event_id"]]))
        self.event_ids = ids
        idx = {e: i for i, e in enumerate(ids)}
        self.n, self.T = len(ids), T
        self.fr = inst["from_event_id"].map(idx).to_numpy()
        self.to = inst["to_event_id"].map(idx).to_numpy()
        self.l = inst["lower"].to_numpy(float)
        self.u = inst["upper"].to_numpy(float)
        self.w = inst["weight"].to_numpy(float)
        self.activity = inst["activity"].to_numpy()
        self.inc = [[] for _ in range(self.n)]        # incident activities
        for a, (i, j) in enumerate(zip(self.fr, self.to)):
            self.inc[i].append(a)
            self.inc[j].append(a)

    def durations(self, v) -> np.ndarray:
        return self.l + np.mod(v[self.to] - v[self.fr] - self.l, self.T)

    def objective(self, v) -> float:
        return float(self.w @ (self.durations(v) - self.l))

    def violation(self, v) -> np.ndarray:
        return np.maximum(0.0, self.durations(v) - self.u)

    def feasible(self, v) -> bool:
        return bool(self.violation(v).sum() < 1e-6)

    def greedy(self, rng) -> np.ndarray:
        """Place events breadth-first; each at the time with the least total
        upper-bound violation (ties: least weighted slack) to placed neighbours."""
        v = np.full(self.n, np.nan)
        t = np.arange(self.T, dtype=float)
        for root in rng.permutation(self.n):
            if not np.isnan(v[root]):
                continue
            v[root] = 0.0
            q = deque([root])
            while q:
                i = q.popleft()
                for a in self.inc[i]:
                    j = self.to[a] if self.fr[a] == i else self.fr[a]
                    if not np.isnan(v[j]):
                        continue
                    cost = self._move_cost(v, j, t)
                    v[j] = float(np.argmin(cost))
                    q.append(j)
        return v

    def _move_cost(self, v, j, t):
        cost = np.zeros(len(t))
        for b in self.inc[j]:
            out = self.fr[b] == j
            o = self.to[b] if out else self.fr[b]
            if np.isnan(v[o]):
                continue
            x = (v[o] - t) if out else (t - v[o])
            d = self.l[b] + np.mod(x - self.l[b], self.T)
            cost += 1e6 * np.maximum(0, d - self.u[b]) + self.w[b] * (d - self.l[b])
        return cost

    def min_conflicts(self, v, rng, seconds: float, noise: float = 0.1):
        """Single-event moves: pick an endpoint of a violated activity and move
        it to its best time (with probability `noise` to a random time among
        those not increasing its violation). Returns the least violated v."""
        t = np.arange(self.T, dtype=float)
        v = v.copy()
        viol = self.violation(v)
        best, best_v = viol.sum(), v.copy()
        t_end = time.time() + seconds
        while time.time() < t_end:
            bad = np.flatnonzero(viol > 0)
            if not len(bad):
                break
            for _ in range(200):
                a = bad[rng.integers(len(bad))]
                j = self.fr[a] if rng.random() < 0.5 else self.to[a]
                cost = self._move_cost(v, j, t)
                if rng.random() < noise:
                    ok = np.flatnonzero(cost // 1e6 <= cost[int(v[j])] // 1e6)
                    v[j] = float(ok[rng.integers(len(ok))])
                else:
                    c = np.flatnonzero(cost == cost.min())
                    v[j] = float(c[rng.integers(len(c))])
            viol = self.violation(v)
            if viol.sum() < best:
                best, best_v = viol.sum(), v.copy()
        return best_v

    def region(self, rng, size: int, v=None) -> np.ndarray:
        """Connected set of events grown from a seed event (an endpoint of a
        violated activity if v is infeasible, else random); neighbours reached
        over heavier activities are taken first."""
        start = int(rng.integers(self.n))
        if v is not None:
            bad = np.flatnonzero(self.violation(v) > 0)
            if len(bad):
                a = bad[rng.integers(len(bad))]
                start = int(self.fr[a] if rng.random() < 0.5 else self.to[a])
        seen, order = {start}, [start]
        q = deque([start])
        while q and len(order) < size:
            i = q.popleft()
            acts = self.inc[i]
            noise = rng.random(len(acts))
            for a in np.array(acts)[np.argsort(-(self.w[acts] + 1) * noise)]:
                j = self.to[a] if self.fr[a] == i else self.fr[a]
                if j not in seen:
                    seen.add(j)
                    order.append(j)
                    q.append(j)
                    if len(order) >= size:
                        break
        return np.array(order)

    def _sub(self, v, S):
        inS = np.zeros(self.n, bool)
        inS[S] = True
        acts = np.flatnonzero(inS[self.fr] | inS[self.to])
        ev = np.unique(np.concatenate([self.fr[acts], self.to[acts]]))
        loc = -np.ones(self.n, int)
        loc[ev] = np.arange(len(ev))
        fixed = {int(loc[e]): float(v[e]) for e in ev if not inS[e]}
        if not fixed:                                   # region is a whole component
            fixed = {0: float(v[ev[0]])}
        return acts, ev, loc, fixed

    def repair(self, v, S, time_limit, threads=None, seed=None):
        """Minimise the total upper-bound violation over events S (others fixed)."""
        acts, ev, loc, fixed = self._sub(v, S)
        n, m, T = len(ev), len(acts), self.T
        fr, to = loc[self.fr[acts]], loc[self.to[acts]]
        l, u = self.l[acts], self.u[acts]
        ar = np.arange(m)
        # rows 0..m-1:  v_j - v_i + T k >= l ;  rows m..2m-1:  v_j - v_i + T k - s <= u
        r = np.concatenate([ar, ar, ar, m + ar, m + ar, m + ar, m + ar])
        c = np.concatenate([to, fr, n + ar, to, fr, n + ar, n + m + ar])
        val = np.concatenate([np.ones(m), -np.ones(m), np.full(m, float(T)),
                              np.ones(m), -np.ones(m), np.full(m, float(T)), -np.ones(m)])
        cost = np.concatenate([np.zeros(n + m), np.ones(m)])
        clo = np.concatenate([np.zeros(n), np.maximum(0, np.ceil((l - (T - 1)) / T)), np.zeros(m)])
        chi = np.concatenate([np.full(n, T - 1.0), np.floor((u + T + T - 1) / T) + 1,
                              np.full(m, highspy.kHighsInf)])
        for e, t in fixed.items():
            clo[e] = chi[e] = t
        rlo = np.concatenate([l, np.full(m, -highspy.kHighsInf)])
        rhi = np.concatenate([np.full(m, highspy.kHighsInf), u])
        integ = ([highspy.HighsVarType.kContinuous] * n + [highspy.HighsVarType.kInteger] * m
                 + [highspy.HighsVarType.kContinuous] * m)
        h = _highs(time_limit, 1e-6, False, threads, seed)
        h.passModel(_lp(n + 2 * m, 2 * m, cost, 0.0, clo, chi, rlo, rhi, r, c, val, integ))
        vv = v[ev]
        k0 = min_k(vv, fr, to, l, T)
        sol = highspy.HighsSolution()
        sol.col_value = list(np.concatenate([vv, k0, np.maximum(0, vv[to] - vv[fr] + T * k0 - u)]))
        h.setSolution(sol)
        h.run()
        res = {"status": h.modelStatusToString(h.getModelStatus())}
        if h.getInfo().primal_solution_status != 2:
            return None, res
        new = v.copy()
        new[ev] = np.round(np.asarray(h.getSolution().col_value)[:n])
        return new, res

    def reoptimise(self, v, S, time_limit, threads=None, seed=None):
        """Solve the PESP for events S with all other events fixed at v."""
        acts, ev, loc, fixed = self._sub(v, S)
        res = solve_arrays(len(ev), loc[self.fr[acts]], loc[self.to[acts]],
                           self.l[acts], self.u[acts], self.w[acts], self.T,
                           fixed=fixed, warm_v=v[ev], time_limit=time_limit,
                           mip_gap=1e-6, threads=threads, random_seed=seed)
        if res["v"] is None:
            return None, res
        new = v.copy()
        new[ev] = np.round(res["v"])
        return new, res

    def to_solution(self, v) -> pd.DataFrame:
        return pd.DataFrame({"activity": self.activity,
                             "duration": self.durations(v).astype(int)})


def lns(p: Problem, *, time_budget=300.0, repair_size=60, size=150, size_min=30,
        size_max=2000, sub_time=10.0, patience=5, seed=0, threads=None,
        v0=None, log=print):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if v0 is None:
        v = p.greedy(rng)
        log(f"greedy start: violation {p.violation(v).sum():.0f}, "
            f"{int((p.violation(v) > 0).sum())} activities  ({time.time() - t0:.1f} s)")
        v = p.min_conflicts(v, rng, seconds=min(30.0, 0.1 * time_budget))
        log(f"min-conflicts: violation {p.violation(v).sum():.0f}, "
            f"{int((p.violation(v) > 0).sum())} activities  ({time.time() - t0:.1f} s)")
    else:
        v = np.asarray(v0, float)

    def score(x):          # lexicographic: violation first, then objective
        return (p.violation(x).sum(), p.objective(x))

    obj = score(v)
    hist = [{"time": time.time() - t0, "iteration": 0, "violation": obj[0],
             "objective": obj[1], "size": size}]
    it, stall = 0, 0
    while time.time() - t0 < time_budget:
        it += 1
        repairing = obj[0] > 0
        S = p.region(rng, min(size, repair_size) if repairing else size, v if repairing else None)
        tl = min(sub_time / 3 if repairing else sub_time, max(1.0, time_budget - (time.time() - t0)))
        step = p.repair if repairing else p.reoptimise
        new, res = step(v, S, tl, threads, int(rng.integers(2**31 - 1)))
        timed_out = res["status"] == "Time limit reached"
        if new is not None and score(new) < tuple(x - 1e-9 for x in obj):
            if repairing and score(new)[0] == 0:
                log(f"{time.time() - t0:7.1f} s  feasible")
            v, obj, stall = new, score(new), 0
            hist.append({"time": time.time() - t0, "iteration": it, "violation": obj[0],
                         "objective": obj[1], "size": size})
            log(f"{time.time() - t0:7.1f} s  it {it:5d}  size {size:5d}  "
                + (f"violation {obj[0]:.0f}" if obj[0] > 0 else f"{obj[1]:.0f}"))
        else:
            stall += 1
        if timed_out:
            size = max(size_min, int(size * 0.8))
        elif stall >= patience:
            size, stall = min(size_max, int(size * 1.25) + 1), 0
    hist.append({"time": time.time() - t0, "iteration": it, "violation": obj[0],
                 "objective": obj[1], "size": size})
    return v, pd.DataFrame(hist)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance", help="PESPlib name (e.g. BL1, R1L1) or path")
    ap.add_argument("--time", type=float, default=300, help="total time budget (s)")
    ap.add_argument("--size", type=int, default=150, help="initial region size (events)")
    ap.add_argument("--sub_time", type=float, default=10, help="time limit per sub-MIP (s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--start", help="start from this .sol file instead of the MIP")
    ap.add_argument("--out", default="out/pesplib")
    a = ap.parse_args(argv)

    inst = load_instance(a.instance)
    name = Path(a.instance).stem
    p = Problem(inst)
    v0 = None
    if a.start:
        ev = evaluate(inst, load_solution(a.start))
        pos = {e: i for i, e in enumerate(p.event_ids)}
        v0 = np.zeros(p.n)
        for e, t in ev["event_times"].items():
            v0[pos[e]] = t
    print(f"{name}: {p.n} events, {len(p.l)} activities, budget {a.time:.0f} s")
    v, hist = lns(p, time_budget=a.time, size=a.size,
                  sub_time=a.sub_time, seed=a.seed, threads=a.threads, v0=v0)
    if not p.feasible(v):
        print(f"no feasible timetable within {a.time:.0f} s: violation {p.violation(v).sum():.0f}"
              " left; give more --time")
        return
    obj = int(round(p.objective(v)))
    check = evaluate(inst, p.to_solution(v).set_index("activity")["duration"])
    assert check["objective"] == obj and not check["bound_violations"], check
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sol = out / f"{name}-{obj}.sol"
    p.to_solution(v).to_csv(sol, sep=";", header=False, index=False)
    hist.to_csv(out / f"{name}_progress.csv", index=False)
    bk = best_solution_path(name)
    msg = f"final {obj}"
    if bk:
        best = int(bk.stem.rsplit("-", 1)[1])
        msg += f"   best known {best}   gap {100 * (obj - best) / best:.2f} %"
    print(msg)
    print(f"solution: {sol}")


if __name__ == "__main__":
    main()
