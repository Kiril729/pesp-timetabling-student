"""Helpers for the assignment notebook.

    from pesptt.notebook import solve, show, timetable, write_config
    solve("configs/q1a.toml")                       # run, then show results
    solve("configs/q1a.toml", timetable__min_rt_supp=3, name="q1a_3pct")
    ev, pr = timetable("q1a")                       # scheduled events / processes
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .experiment import run, run_sweep
from .network import REPO


def _out(name: str) -> Path:
    return REPO / "out" / name


def _value(v) -> str:
    return json.dumps(v) if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else str(v)


def solve(config: str, plots: bool = True, **changes):
    """Run a configuration. Keyword arguments change single values, with
    '__' between section and key: timetable__min_rt_supp=3, name="my_run"."""
    sets = [f"{k.replace('__', '.')}={_value(v)}" for k, v in changes.items()]
    p = Path(config)
    cfg = load_config(p if p.is_absolute() else REPO / p, sets)
    if cfg.sweep:
        df = run_sweep(cfg)
        if plots:
            _image(cfg.out_dir / "sweep.png")
        return df
    s = run(cfg)
    if plots:
        show(cfg.name)
    return s


def _image(path: Path, width: int = 900):
    if path.exists():
        from IPython.display import Image, display
        display(Image(filename=str(path), width=width))


def show(name: str, delays: bool = True):
    """Time-distance diagram and (optionally) delay plots of a finished run."""
    out = _out(name)
    _image(out / "time_distance.png")
    if delays:
        _image(out / "delay_map.png")
        _image(out / "td_delays_zoom.png")


def summary(*names: str) -> pd.DataFrame:
    """Summaries of finished runs side by side."""
    rows = {n: json.loads((_out(n) / "summary.json").read_text()) for n in names}
    keep = ["status", "objval", "supp_total", "supp_run", "supp_dwell", "supp_connection",
            "supp_turnaround", "RobustCost", "cpu_s"]
    return pd.DataFrame(rows).reindex(keep)


def timetable(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scheduled events and processes of a finished run, with line and station
    names on the processes."""
    out = _out(name)
    ev = pd.read_csv(out / "timetable_events.csv")
    pr = pd.read_csv(out / "timetable_processes.csv")
    e = ev.set_index("event_id")
    for side, col in (("from", "from_event_id"), ("to", "to_event_id")):
        pr[f"{side}_line"] = pr[col].map(e["line_id"])
        pr[f"{side}_station"] = pr[col].map(e["station_abbr"])
        pr[f"{side}_event"] = pr[col].map(e["event_type"])
    return ev, pr


def write_config(name: str, text: str) -> Path:
    """Write configs/<name>.toml (handy in Colab)."""
    p = REPO / "configs" / f"{name}.toml"
    p.write_text(text.strip() + "\n")
    print(f"written {p.relative_to(REPO)}")
    return p
