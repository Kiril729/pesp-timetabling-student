"""Collect results and configurations for submission.

Students list which configuration answers which question; this module runs
whatever is missing or out of date, and writes submission_<group>.zip with

    results.csv        one row per question: status, objective, supplements,
                       RobustCost, T_min (period sweeps) ...
    resolved/<q>.json  the fully resolved configuration (reruns exactly)
    configs/...        the TOML files used, including the files they extend
    meta.json          group, members, date, package versions

From Python / the notebook:

    from pesptt.submission import make_submission
    make_submission("G07", {"1a": "configs/q1a.toml", "1c": "configs/q1c.toml", ...},
                    members=["Name 1", "Name 2"])

Command line:

    python3 -m pesptt.submission G07 1a=configs/q1a.toml 1c=configs/q1c.toml ...
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import zipfile
from importlib import metadata
from pathlib import Path

import pandas as pd

from .config import Config, from_dict, load_config
from .experiment import run, run_sweep
from .network import REPO

# Question ids used in results.csv and by the grading script, with what is expected.
QUESTIONS = {
    "1a": "efficient timetable",
    "1c": "regular 15-minute timetable (also used for 2 and 4a)",
    "3b": "1c + connection IC1701 -> S19801 at Gd",
    "3c": "IC1701 overtakes S19801 at Gd",
    "4b": "sweep over min/max running time supplement",
    "4c": "sweep over solver seed and tie-break",
    "5a": "sweep over the period T (model of 1a)",
    "6_targeted": "1c + targeted buffers",
    "6_uniform": "1c + uniform supplement increase",
    "7a": "sweep over the period T with ETCS headways",
    "7b": "1c with ETCS headways",
    "8a": "1c + one freight path",
    "8c": "1c + the largest number of freight paths that is feasible",
}

COLUMNS = ["question", "config", "kind", "status", "objval", "supp_total", "supp_run",
           "supp_dwell", "supp_connection", "RobustCost", "T_min", "sweep_runs",
           "sweep_feasible", "RobustCost_min", "RobustCost_max", "trains", "constraints",
           "overrides"]


def _chain(path: Path) -> list[Path]:
    """The config file and every file it extends."""
    import tomllib
    out, p = [], path.resolve()
    while p is not None and p not in out:
        out.append(p)
        with open(p, "rb") as f:
            base = tomllib.load(f).get("extends")
        p = (p.parent / base).resolve() if base else None
    return out


def _fresh(cfg: Config) -> bool:
    f = cfg.out_dir / "config_resolved.json"
    return f.exists() and json.loads(f.read_text()) == json.loads(json.dumps(cfg.to_dict()))


def summarise(cfg: Config, rerun: bool = False, quiet: bool = True) -> dict:
    """One results row for a configuration (running it if needed)."""
    row = {"kind": "sweep" if cfg.sweep else "single", "trains": len(cfg.trains),
           "constraints": len(cfg.constraints), "overrides": len(cfg.overrides)}
    if cfg.sweep:
        f = cfg.out_dir / "sweep.csv"
        if rerun or not _fresh(cfg) or not f.exists():
            df = run_sweep(cfg)
        else:
            df = pd.read_csv(f)
        ok = df["status"] == "Optimal"
        row |= {"status": "sweep", "sweep_runs": len(df), "sweep_feasible": int(ok.sum())}
        if "RobustCost" in df and ok.any():
            row |= {"RobustCost_min": df.loc[ok, "RobustCost"].min(),
                    "RobustCost_max": df.loc[ok, "RobustCost"].max()}
        if list(cfg.sweep) == ["timetable.T"] and ok.any():
            row["T_min"] = int(df.loc[ok, "timetable.T"].min())
        return row
    f = cfg.out_dir / "summary.json"
    if rerun or not _fresh(cfg) or not f.exists():
        s = run(cfg, quiet=quiet)
    else:
        s = json.loads(f.read_text())
    return row | {k: s.get(k) for k in ("status", "objval", "supp_total", "supp_run",
                                        "supp_dwell", "supp_connection", "RobustCost")}


def make_submission(group: str, questions: dict[str, str], members=(), rerun: bool = False,
                    out: str | Path | None = None) -> Path:
    unknown = set(questions) - set(QUESTIONS)
    if unknown:
        raise KeyError(f"unknown question ids {sorted(unknown)}; use {list(QUESTIONS)}")
    group = "".join(c for c in str(group) if c.isalnum() or c in "-_") or "group"
    rows, files, resolved = [], set(), {}
    for q, path in questions.items():
        p = Path(path)
        if not p.is_absolute():
            p = (Path.cwd() / p) if (Path.cwd() / p).exists() else REPO / p
        cfg = load_config(p)
        print(f"[{q}] {p.name}")
        rows.append({"question": q, "config": p.name} | summarise(cfg, rerun))
        files.update(_chain(p))
        resolved[q] = cfg.to_dict()
    res = pd.DataFrame(rows).reindex(columns=COLUMNS)
    vers = {}
    for pkg in ("highspy", "numpy", "pandas", "scipy"):
        try:
            vers[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    meta = {"group": group, "members": list(members), "created": dt.datetime.now().isoformat(
        timespec="seconds"), "versions": vers}

    out = Path(out) if out else Path.cwd() / f"submission_{group}.zip"
    root = REPO.resolve()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("results.csv", res.to_csv(index=False))
        z.writestr("meta.json", json.dumps(meta, indent=2))
        for q, d in resolved.items():
            z.writestr(f"resolved/{q}.json", json.dumps(d, indent=2, default=float))
        for f in sorted(files):
            try:
                arc = f.relative_to(root)
            except ValueError:
                arc = Path("other") / f.name
            z.write(f, f"configs/{arc}")
    with pd.option_context("display.width", 160, "display.max_columns", 12):
        print(res[["question", "config", "status", "objval", "supp_total", "RobustCost",
                   "T_min", "sweep_feasible"]].to_string(index=False))
    print(f"\nwritten: {out}  -> upload this file together with your report (PDF)")
    return out


def load_resolved(d: dict) -> Config:
    return from_dict(d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group")
    ap.add_argument("items", nargs="+", metavar="QUESTION=CONFIG")
    ap.add_argument("--members", nargs="*", default=[])
    ap.add_argument("--rerun", action="store_true", help="rerun every configuration")
    a = ap.parse_args(argv)
    q = dict(x.split("=", 1) for x in a.items)
    make_submission(a.group, q, a.members, a.rerun)


if __name__ == "__main__":
    main()
