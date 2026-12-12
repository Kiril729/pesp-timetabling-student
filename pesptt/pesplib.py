"""PESPlib instances (https://timpasslib.aalto.fi/pesplib.html).

Instance lines:  N; O; T; L; U; W  (activity, origin event, target event,
lower bound, upper bound, weight), period T = 60 for all instances.
Solution lines:  N; D  (activity, duration).  Objective = sum W * (D - L).

    python3 -m pesptt.pesplib               # verify all best known solutions
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .network import NETWORKS

ROOT = NETWORKS / "pesplib"
PERIOD = 60


def _read_rows(path) -> list[list[str]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            rows.append([x.strip() for x in line.split(";") if x.strip() != ""])
    return rows


def load_instance(name_or_path) -> pd.DataFrame:
    p = Path(name_or_path)
    if not p.exists():
        p = ROOT / "instances" / f"{name_or_path}.txt"
    df = pd.DataFrame(_read_rows(p), columns=["activity", "from_event_id", "to_event_id",
                                              "lower", "upper", "weight"]).astype(int)
    return df


def load_solution(path) -> pd.Series:
    df = pd.DataFrame(_read_rows(path), columns=["activity", "duration"]).astype(int)
    return df.set_index("activity")["duration"]


def best_solution_path(name: str) -> Path | None:
    hits = sorted((ROOT / "best_solutions").glob(f"{name}-*.sol"),
                  key=lambda f: int(f.stem.rsplit("-", 1)[1]))
    return hits[0] if hits else None


def evaluate(inst: pd.DataFrame, dur: pd.Series, T: int = PERIOD) -> dict:
    """Check bounds and periodic consistency; return objective and violations.

    Event times pi are derived from the given durations along a spanning
    forest; every other given activity must satisfy pi_j - pi_i = D (mod T).
    Activities missing from the solution (some published files omit
    weight-0 activities) get D = l + ((pi_j - pi_i - l) mod T), the only
    candidate within [l, l + T), and are bound-checked as well.
    """
    have = inst["activity"].isin(dur.index).to_numpy()
    d = np.zeros(len(inst), dtype=np.int64)
    d[have] = dur.reindex(inst.loc[have, "activity"]).to_numpy()
    l, u, w = inst["lower"].to_numpy(), inst["upper"].to_numpy(), inst["weight"].to_numpy()
    fr_ids, to_ids = inst["from_event_id"].to_numpy(), inst["to_event_id"].to_numpy()
    adj = defaultdict(list)
    for a in np.flatnonzero(have):
        adj[fr_ids[a]].append((to_ids[a], d[a]))
        adj[to_ids[a]].append((fr_ids[a], -d[a]))
    pi = {}
    for s in adj:
        if s in pi:
            continue
        pi[s] = 0
        q = deque([s])
        while q:
            i = q.popleft()
            for j, dd in adj[i]:
                if j not in pi:
                    pi[j] = (pi[i] + dd) % T
                    q.append(j)
    fr = pd.Series(fr_ids).map(pi).to_numpy(float)
    to = pd.Series(to_ids).map(pi).to_numpy(float)
    unknown = ~have & (np.isnan(fr) | np.isnan(to))
    if unknown.any():
        raise ValueError(f"{unknown.sum()} activities neither given nor derivable")
    miss = ~have
    d[miss] = (l[miss] + np.mod(to[miss] - fr[miss] - l[miss], T)).astype(np.int64)
    periodic_viol = int((np.mod(to[have] - fr[have] - d[have], T) != 0).sum())
    bound_viol = int(((d < l) | (d > u)).sum())
    return {"objective": int((w * (d - l)).sum()), "bound_violations": bound_viol,
            "periodic_violations": periodic_viol, "derived_activities": int(miss.sum()),
            "durations": d, "event_times": pi}


def stats(inst: pd.DataFrame) -> dict:
    span = inst["upper"] - inst["lower"]
    return {"events": int(pd.concat([inst["from_event_id"], inst["to_event_id"]]).nunique()),
            "activities": len(inst),
            "free_activities": int((span >= PERIOD - 1).sum()),
            "fixed_activities": int((span == 0).sum()),
            "total_weight": int(inst["weight"].sum())}


def main():
    rows = []
    for f in sorted((ROOT / "instances").glob("*.txt")):
        name = f.stem
        inst = load_instance(f)
        row = {"instance": name} | stats(inst)
        sp = best_solution_path(name)
        if sp:
            ev = evaluate(inst, load_solution(sp))
            claimed = int(sp.stem.rsplit("-", 1)[1])
            row |= {"best_known": claimed, "recomputed": ev["objective"],
                    "derived": ev["derived_activities"],
                    "ok": ev["objective"] == claimed and not ev["bound_violations"]
                    and not ev["periodic_violations"]}
        rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "instances_overview.csv", index=False)


if __name__ == "__main__":
    main()
