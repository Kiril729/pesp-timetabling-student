"""Experiment configuration: TOML files -> typed Config.

Precedence: dataclass defaults < config file (and the files it `extends`)
< command-line `--set section.key=value`.

Merging with `extends`: tables are merged key by key; the lists
`constraints`, `overrides` and `trains` are appended to those of the base file, so a
config for question 3 can extend the one for question 1c.
"""
from __future__ import annotations

import dataclasses as dc
import json
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd

from .network import REPO as ROOT


@dc.dataclass
class Timetable:
    T: int = 0                     # period (s); 0 = the network's period
    min_rt_supp: float = 5.0       # % on technical running time (always scheduled)
    max_rt_supp: float = 20.0      # %
    max_dwell_buffer: float = 120.0  # s above minimum dwell
    headway_dep: float = 0.0       # s between departures; 0 = network data (120 s here)
    headway_arr: float = 0.0       # s between arrivals; 0 = network data (180 s here)


@dc.dataclass
class Weights:
    run: float = 1.0
    dwell: float = 1.0
    infra: float = 0.0
    connection: float = 1.0
    turnaround: float = 0.0
    sync: float = 0.0


@dc.dataclass
class Solver:
    time_limit: float = 300.0
    mip_gap: float = 1e-4
    threads: int = 0               # 0 = HiGHS default
    random_seed: int = -1          # -1 = HiGHS default; vary to see solver-dependent ties
    verbose: bool = False
    tie_break: str = "none"        # "none", "headway_buffer", "max_min_headway"
    tie_break_cap: float = 60.0    # s of headway buffer that still counts
    tie_break_tol: float = 0.0     # s the base objective may worsen in phase 2


@dc.dataclass
class Robustness:
    enabled: bool = True
    H: int = 4
    scenarios: str = "generated"   # "generated" (keyed, [disturbances]) or "legacy" (.mat, positional)
    matlab_compat: bool = False    # rollout as multiplyEAG_v2 (drops valid arcs in period H-1)
    method: str = "fast"           # "fast" (longest path) or "lp"


@dc.dataclass
class Disturbances:
    n: int = 10                    # number of scenarios
    mu: float = 5.0                # mean primary delay (s), round(Exp(mu))
    seed: int = 1
    p: float = 1.0                 # probability that an eligible process is disturbed
    types: list = dc.field(default_factory=lambda: ["run", "thru"])
    exclude_terminal_runs: bool = True
    file: str = ""                 # default: scenarios/<network>/<parameters>.csv (created if missing)

    def path(self, H: int, network: str) -> Path:
        if self.file:
            return ROOT / self.file
        tag = (f"mu{self.mu:g}_n{self.n}_H{H}_seed{self.seed}_p{self.p:g}_"
               f"{'-'.join(self.types)}{'' if self.exclude_terminal_runs else '_term'}")
        return ROOT / "scenarios" / network / f"{tag}.csv"


@dc.dataclass
class Output:
    dir: str = "out"               # results go to <dir>/<name>
    plot: bool = True


@dc.dataclass
class Config:
    name: str = "base"
    network: str = "den_haag_utrecht"   # folder in networks/ (or a path)
    timetable: Timetable = dc.field(default_factory=Timetable)
    weights: Weights = dc.field(default_factory=Weights)
    solver: Solver = dc.field(default_factory=Solver)
    robustness: Robustness = dc.field(default_factory=Robustness)
    disturbances: Disturbances = dc.field(default_factory=Disturbances)
    output: Output = dc.field(default_factory=Output)
    constraints: list = dc.field(default_factory=list)  # added processes (sync, connection)
    overrides: list = dc.field(default_factory=list)    # changed bounds of existing processes
    trains: list = dc.field(default_factory=list)       # added train paths (see pesptt/edits.py)
    sweep: dict = dc.field(default_factory=dict)        # "section.key" -> list of values

    @property
    def out_dir(self) -> Path:
        return ROOT / self.output.dir / self.name

    def to_dict(self) -> dict:
        return dc.asdict(self)

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    def with_values(self, values: dict[str, Any], name: str | None = None) -> "Config":
        d = self.to_dict()
        for key, v in values.items():
            _set_dotted(d, key, v)
        d["sweep"] = {}
        if name:
            d["name"] = name
        return from_dict(d)


# ---------------------------------------------------------------- loading
_LIST_KEYS = ("constraints", "overrides", "trains")


def _read(path: Path, seen: tuple = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular extends: {path}")
    with open(path, "rb") as f:
        d = tomllib.load(f)
    base_name = d.pop("extends", None)
    if base_name is None:
        return d
    base = _read(path.parent / base_name, seen + (path,))
    return _merge(base, d)


def _merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for k, v in child.items():
        if k in _LIST_KEYS:
            out[k] = list(base.get(k, [])) + list(v)
        elif k == "sweep":
            out[k] = v  # a sweep is never inherited piecewise
        elif isinstance(v, dict) and isinstance(base.get(k), dict):
            out[k] = _merge(base[k], v)
        else:
            out[k] = v
    return out


def _set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            raise KeyError(f"unknown section '{p}' in '{key}'")
        cur = cur[p]
    if parts[-1] not in cur:
        raise KeyError(f"unknown parameter '{key}'")
    cur[parts[-1]] = value


def _parse_value(s: str) -> Any:
    try:
        return tomllib.loads(f"v = {s}")["v"]
    except tomllib.TOMLDecodeError:
        return s  # bare string


def from_dict(d: dict) -> Config:
    kw = {}
    sections = {f.name: f.type for f in dc.fields(Config)}
    for k, v in d.items():
        if k not in sections:
            raise KeyError(f"unknown top-level key '{k}' (allowed: {', '.join(sections)})")
        cls = {"timetable": Timetable, "weights": Weights, "solver": Solver,
               "robustness": Robustness, "disturbances": Disturbances,
               "output": Output}.get(k)
        if cls is None:
            kw[k] = v
            continue
        allowed = {f.name for f in dc.fields(cls)}
        bad = set(v) - allowed
        if bad:
            raise KeyError(f"unknown key(s) {sorted(bad)} in [{k}] (allowed: {sorted(allowed)})")
        kw[k] = cls(**v)
    cfg = Config(**kw)
    for key, vals in cfg.sweep.items():
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"sweep '{key}' must be a non-empty list")
        _set_dotted(cfg.to_dict(), key, None)  # validates the key
    return cfg


def load_config(path: str | Path | None = None, sets: list[str] = ()) -> Config:
    d = _read(Path(path)) if path else {}
    if path and "name" not in d:
        d["name"] = Path(path).stem
    full = Config().to_dict()
    full = _merge(full, d) if d else full
    for s in sets:
        if "=" not in s:
            raise ValueError(f"--set expects section.key=value, got '{s}'")
        k, v = s.split("=", 1)
        _set_dotted(full, k.strip(), _parse_value(v.strip()))
    return from_dict(full)


# ---------------------------------------------------------------- event references
_REF_KEYS = {"line": "line_id", "station": "station_abbr", "event": "event_type",
             "run": "hourlyrunno", "far": "farstation_abbr", "direction": "direction"}


def resolve_event(events: pd.DataFrame, ref) -> int:
    """Event id from an int id or a table like {line, station, event[, run, far]}."""
    if isinstance(ref, int):
        if ref not in set(events["event_id"]):
            raise KeyError(f"event id {ref} does not exist")
        return ref
    bad = set(ref) - set(_REF_KEYS)
    if bad:
        raise KeyError(f"unknown event key(s) {sorted(bad)}; use {sorted(_REF_KEYS)}")
    m = pd.Series(True, index=events.index)
    for k, v in ref.items():
        m &= events[_REF_KEYS[k]].astype(str) == str(v)
    hits = events.loc[m, "event_id"].tolist()
    if len(hits) != 1:
        found = "no event" if not hits else f"{len(hits)} events {hits}"
        raise KeyError(f"{ref} matches {found}; add run/far/direction to disambiguate")
    return int(hits[0])


def apply_network_edits(cfg: Config, events: pd.DataFrame, processes: pd.DataFrame
                        ) -> tuple[pd.DataFrame, list[dict]]:
    """Apply [[overrides]] then [[constraints]] to the processes (after add_maxdur).

    Returns the new processes and a log of what was changed or added.
    """
    from .bounds import add_process
    pr = processes.copy()
    log = []
    for o in cfg.overrides:
        i, j = resolve_event(events, o["from"]), resolve_event(events, o["to"])
        sel = (pr["from_event_id"] == i) & (pr["to_event_id"] == j)
        if "type" in o:
            sel &= pr["process_type"] == o["type"]
        if sel.sum() != 1:
            raise KeyError(f"override {i}->{j}: matches {int(sel.sum())} processes")
        old = pr.loc[sel, ["mindur", "maxdur"]].iloc[0].tolist()
        for col, key in (("mindur", "min"), ("maxdur", "max")):
            if key in o:
                pr.loc[sel, col] = float(o[key])
        log.append({"action": "override", "from": i, "to": j,
                    "type": pr.loc[sel, "process_type"].iloc[0],
                    "old": old, "new": pr.loc[sel, ["mindur", "maxdur"]].iloc[0].tolist(),
                    "note": o.get("note", "")})
    for c in cfg.constraints:
        i, j = resolve_event(events, c["from"]), resolve_event(events, c["to"])
        pr = add_process(pr, i, j, c["min"], c["max"], c["type"])
        log.append({"action": "add", "from": i, "to": j, "type": c["type"],
                    "new": [c["min"], c["max"]], "note": c.get("note", "")})
    return pr, log
