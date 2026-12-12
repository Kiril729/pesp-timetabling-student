"""Primary delay scenarios keyed by process identity.

The legacy DisturbanceScenarios.mat stores, per scenario, a vector R whose
k-th entry is added to the k-th process of the rolled-out graph. Which
process that is depends on the timetable (deleted arcs) and on added
processes, so the same R hits different processes for different
timetables. Here every delay is attached to a process identity
(period, from_event_id, to_event_id, process_type) of the one-period graph,
so every timetable is tested against exactly the same disturbances.

Default model, fitted to the legacy scenarios (see pesptt/analyse_legacy.py):
each run and thru process, except a run into a line's terminus, gets an
independent primary delay round(Exp(mu)) seconds, mu = 5, in each of H periods.

    python3 -m pesptt.scenarios --network den_haag_utrecht --n 10 --mu 5 --H 4 --seed 1 --out x.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["period", "from_event_id", "to_event_id", "process_type"]


def eligible_processes(network, types=("run", "thru"), exclude_terminal_runs: bool = True,
                       processes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Processes of the one-period graph that can receive a primary delay."""
    pr = network.processes if processes is None else processes
    pr = pr[pr["process_type"].isin(types)]
    if exclude_terminal_runs:
        last = network.termini()
        pr = pr[~((pr["process_type"] == "run") & pr["to_event_id"].isin(last))]
    return pr[["from_event_id", "to_event_id", "process_type"]].reset_index(drop=True)


def generate(network, n: int = 10, mu: float = 5.0,
             H: int = 4, seed: int = 1, types=("run", "thru"),
             exclude_terminal_runs: bool = True, distribution: str = "exponential",
             p: float = 1.0) -> pd.DataFrame:
    """Draw n scenarios. Returns one row per (scenario, period, eligible process).

    distribution: "exponential" -> round(Exp(mu)) seconds (legacy model);
    p: probability that an eligible process is disturbed at all (legacy: 1).
    """
    base = eligible_processes(network, types, exclude_terminal_runs)
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(1, n + 1):
        for h in range(1, H + 1):
            if distribution == "exponential":
                d = np.round(rng.exponential(mu, len(base)))
            else:
                raise ValueError(f"unknown distribution '{distribution}'")
            if p < 1.0:
                d = d * (rng.random(len(base)) < p)
            frames.append(base.assign(scenario=s, period=h, delay=d.astype(int)))
    df = pd.concat(frames, ignore_index=True)
    return df[["scenario"] + KEY + ["delay"]]


def save(df: pd.DataFrame, path, meta: dict | None = None) -> None:
    path = Path(path)
    header = "".join(f"# {k}: {v}\n" for k, v in (meta or {}).items())
    with open(path, "w") as f:
        f.write(header)
        df.to_csv(f, index=False)


def load(path) -> pd.DataFrame:
    # files written before the rename call the rolled-out period "hour"
    return pd.read_csv(path, comment="#").rename(columns={"hour": "period"})


def to_scenarios(df: pd.DataFrame, processesH: pd.DataFrame) -> list[dict]:
    """Align keyed delays to a rolled-out graph (needs rollout's period/base_* columns).

    Returns scenario dicts like load_disturbances() gives, with R aligned
    to processesH row by row (0 for processes without a primary delay).
    """
    keyH = processesH.rename(columns={"from_event_id": "_f", "to_event_id": "_t"}).rename(
        columns={"base_from": "from_event_id", "base_to": "to_event_id"})[KEY]
    out = []
    for s, g in df.groupby("scenario"):
        m = keyH.merge(g[KEY + ["delay"]], on=KEY, how="left", validate="many_to_one")
        R = m["delay"].fillna(0).to_numpy(float)
        missing = len(g) - int(m["delay"].notna().sum())
        if missing:
            raise ValueError(f"scenario {s}: {missing} delayed processes not in the rolled-out graph "
                             "(H in the scenario file larger than robustness.H?)")
        out.append({"id": int(s), "R": R, "initialDelay": float(R.sum()),
                    "minDelay": float(g["delay"].min()), "maxDelay": float(g["delay"].max())})
    return out


def load_legacy(path):
    """Read a MATLAB DisturbanceScenarios.mat: (mu, list of scenario dicts with positional R)."""
    import scipy.io as sio
    d = sio.loadmat(path)["DisturbanceScenarios"][0, 0]
    mu = float(np.asarray(d["mu"]).item())
    out = []
    for e in d["scenario"].ravel():
        out.append({"id": int(np.asarray(e["id"]).item()),
                    "R": np.asarray(e["R"]).ravel().astype(float),
                    "initialDelay": float(np.asarray(e["initialDelay"]).item()),
                    "minDelay": float(np.asarray(e["minDelay"]).item()),
                    "maxDelay": float(np.asarray(e["maxDelay"]).item())})
    return mu, out


def main(argv=None):
    from .network import load_network
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="den_haag_utrecht")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mu", type=float, default=5.0)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--types", default="run,thru")
    ap.add_argument("--keep_terminal_runs", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    net = load_network(a.network)
    df = generate(net, a.n, a.mu, a.H, a.seed, tuple(a.types.split(",")),
                  not a.keep_terminal_runs, p=a.p)
    save(df, a.out, {"network": a.network, "n": a.n, "mu": a.mu, "H": a.H, "seed": a.seed,
                     "p": a.p, "types": a.types, "exclude_terminal_runs": not a.keep_terminal_runs})
    tot = df.groupby("scenario")["delay"].sum()
    print(f"{a.out}: {a.n} scenarios, {len(df) // a.n} delayed processes each, "
          f"total primary delay {tot.min()}-{tot.max()} s (mean {tot.mean():.0f})")


if __name__ == "__main__":
    main()
