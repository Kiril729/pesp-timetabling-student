"""Networks: a folder with events, processes, optional stations and a network.toml.

    networks/<name>/
        network.toml     name, period, [files], [categories], [headways]
        events.csv       event_id, line_id, hourlyrunno, direction, segmentno,
                         station_abbr, farstation_abbr, event_type, time, track
        processes.csv    from_event_id, to_event_id, mindur, scheddur, maxdur, process_type
        stations.csv     station_abbr[, name, lat, lon, km]   (optional; used for plots)

`mindur` in processes.csv is the technical minimum process time. Bounds for
the timetabling model are derived from it (bounds.add_bounds).
"""
from __future__ import annotations

import re
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
NETWORKS = REPO / "networks"

CHAIN_TYPES = ("run", "dwell", "thru")          # processes that move one train along its route
KNOWN_TYPES = CHAIN_TYPES + ("infra", "turnaround", "connection", "sync")
DEP_TYPES = ("0-dep", "1-depthru")
ARR_TYPES = ("2-arrthru", "3-arr")


class NetworkError(ValueError):
    pass


@dataclass
class Network:
    name: str
    root: Path
    period: int
    events: pd.DataFrame
    processes: pd.DataFrame
    stations: pd.DataFrame | None = None
    categories: list = field(default_factory=list)     # [(regex, category)]
    headways: dict = field(default_factory=dict)       # {"dep": s, "arr": s}
    legacy_scenarios: Path | None = None
    description: str = ""

    # ---------------------------------------------------------------- lines
    @property
    def train_ids(self) -> pd.Series:
        """One id per train run: line_id, plus '#r' when a line has several runs per period."""
        ev = self.events
        runs = ev.groupby("line_id")["hourlyrunno"].transform("nunique")
        return np.where(runs > 1, ev["line_id"].astype(str) + "#" + ev["hourlyrunno"].astype(str),
                        ev["line_id"].astype(str))

    def category(self, line_id: str) -> str:
        base = str(line_id).split("#")[0].rsplit("_h", 1)[0]
        for rx, cat in self.categories:
            if re.search(rx, base):
                return cat
        return "Other"

    def category_order(self) -> list[str]:
        cats = [c for _, c in self.categories]
        if any(self.category(l) == "Other" for l in self.events["line_id"].unique()):
            cats.append("Other")
        return list(dict.fromkeys(cats))

    def chains(self) -> dict[str, list[int]]:
        """Event ids of every train in route order (following run/dwell/thru processes)."""
        pr = self.processes[self.processes["process_type"].isin(CHAIN_TYPES)]
        nxt = dict(zip(pr["from_event_id"], pr["to_event_id"]))
        has_pred = set(pr["to_event_id"])
        tid = pd.Series(self.train_ids, index=self.events["event_id"])
        out = {}
        for e in self.events["event_id"]:
            if e in has_pred:
                continue
            seq = [e]
            while seq[-1] in nxt:
                seq.append(nxt[seq[-1]])
            out.setdefault(tid[e], []).extend(seq)
        return out

    def termini(self) -> set[int]:
        """Last event of every train (its terminus arrival)."""
        return {seq[-1] for seq in self.chains().values()}

    # ---------------------------------------------------------------- geometry
    def station_order(self) -> list[str]:
        if self.stations is not None:
            return list(self.stations["station_abbr"])
        seen = []
        for seq in self.chains().values():
            for s in self.events.set_index("event_id").loc[seq, "station_abbr"]:
                if s not in seen:
                    seen.append(s)
        return seen

    def station_positions(self) -> tuple[dict, str]:
        """Position of each station for time-distance plots, and the axis label."""
        st = self.stations
        if st is not None and "km" in st and st["km"].notna().all():
            return dict(zip(st["station_abbr"], st["km"])), "distance (km)"
        # fallback: cumulative minimum running time along the longest train
        chains = self.chains()
        longest = max(chains.values(), key=len)
        e = self.events.set_index("event_id")
        pr = self.processes.set_index(["from_event_id", "to_event_id"])["mindur"]
        pos, t = {}, 0.0
        for a, b in zip(longest, longest[1:]):
            pos.setdefault(e.loc[a, "station_abbr"], t / 60)
            t += float(pr.get((a, b), 0))
        pos.setdefault(e.loc[longest[-1], "station_abbr"], t / 60)
        for s in self.station_order():          # stations not on the longest train
            pos.setdefault(s, max(pos.values()) + 1)
        return pos, "position (min of minimum running time)"

    def is_linear(self) -> bool:
        """True when every train visits stations in the order of station_order (or reverse)."""
        order = {s: i for i, s in enumerate(self.station_order())}
        e = self.events.set_index("event_id")["station_abbr"]
        for seq in self.chains().values():
            idx = [order.get(s, -1) for s in e.loc[seq]]
            idx = [i for k, i in enumerate(idx) if k == 0 or i != idx[k - 1]]
            d = np.diff(idx)
            if (d == 0).all() or not ((d > 0).all() or (d < 0).all()):
                return False
        return True

    # ---------------------------------------------------------------- checks
    def validate(self, strict: bool = True) -> list[str]:
        """Check the data; raises NetworkError on errors (strict) and returns warnings."""
        errs, warns = [], []
        ev, pr = self.events, self.processes
        if ev["event_id"].duplicated().any():
            errs.append(f"duplicate event_id: {ev.loc[ev['event_id'].duplicated(), 'event_id'].tolist()[:5]}")
        ids = set(ev["event_id"])
        for c in ("from_event_id", "to_event_id"):
            bad = pr.loc[~pr[c].isin(ids), c]
            if len(bad):
                errs.append(f"processes.{c} refers to unknown events: {bad.tolist()[:5]}")
        unk = set(pr["process_type"]) - set(KNOWN_TYPES)
        if unk:
            errs.append(f"unknown process_type(s) {sorted(unk)}; known: {KNOWN_TYPES}")
        if pr["mindur"].isna().any() or (pr["mindur"] < 0).any():
            errs.append("mindur must be a number >= 0 for every process")
        if (pr["from_event_id"] == pr["to_event_id"]).any():
            errs.append("process from an event to itself")
        bad_et = set(ev["event_type"]) - set(DEP_TYPES + ARR_TYPES)
        if bad_et:
            warns.append(f"unknown event_type(s) {sorted(bad_et)}")
        if not errs:
            ch = pr[pr["process_type"].isin(CHAIN_TYPES)]
            for c in ("from_event_id", "to_event_id"):
                d = ch[c][ch[c].duplicated()]
                if len(d):
                    errs.append(f"run/dwell/thru processes branch at events {d.tolist()[:5]} "
                                "(each event may have one predecessor and one successor)")
            tid = pd.Series(self.train_ids, index=ev["event_id"])
            cross = ch[tid.loc[ch["from_event_id"]].to_numpy() != tid.loc[ch["to_event_id"]].to_numpy()]
            if len(cross):
                errs.append(f"run/dwell/thru processes connect different trains: "
                            f"{list(zip(cross['from_event_id'], cross['to_event_id']))[:5]}")
            if not errs:
                seen = sum(len(s) for s in self.chains().values())
                if seen < len(ev):
                    errs.append("run/dwell/thru processes contain a cycle")
            nochain = ids - set(ch["from_event_id"]) - set(ch["to_event_id"])
            if nochain:
                warns.append(f"{len(nochain)} events belong to no run/dwell/thru process: {sorted(nochain)[:5]}")
        if self.stations is not None:
            miss = set(ev["station_abbr"]) - set(self.stations["station_abbr"])
            if miss:
                errs.append(f"stations.csv lacks stations {sorted(miss)}")
        if errs and strict:
            raise NetworkError(f"network '{self.name}':\n  " + "\n  ".join(errs))
        return errs + warns

    def summary(self) -> str:
        pr = self.processes["process_type"].value_counts().to_dict()
        return (f"{self.name}: {len(self.events)} events, {len(self.processes)} processes {pr}, "
                f"{len(self.chains())} trains, period {self.period} s")


def read_events(path) -> pd.DataFrame:
    ev = pd.read_csv(path, dtype={"track": str})
    for c, default in (("hourlyrunno", 1), ("direction", 0), ("segmentno", 0)):
        if c not in ev:
            ev[c] = default
    if "farstation_abbr" not in ev:
        ev["farstation_abbr"] = ""
    ev["event_id"] = ev["event_id"].astype(int)
    ev["time"] = pd.to_numeric(ev.get("time", 0), errors="coerce").fillna(0).astype(int)
    return ev


def read_processes(path) -> pd.DataFrame:
    pr = pd.read_csv(path)
    for c in ("from_event_id", "to_event_id"):
        pr[c] = pr[c].astype(int)
    for c in ("mindur", "scheddur", "maxdur"):
        pr[c] = pd.to_numeric(pr[c], errors="coerce") if c in pr else np.nan
    pr["process_type"] = pr["process_type"].astype(str).str.strip()
    return pr


def load_network(name_or_path, validate: bool = True) -> Network:
    """Load networks/<name> (or a folder path) and validate it."""
    p = Path(name_or_path)
    root = p if p.is_dir() else NETWORKS / str(name_or_path)
    meta_path = root / "network.toml"
    if not meta_path.exists():
        raise NetworkError(f"no network.toml in {root}")
    meta = tomllib.loads(meta_path.read_text())
    files = {"events": "events.csv", "processes": "processes.csv", "stations": "stations.csv"}
    files |= meta.get("files", {})
    stations = None
    if (root / files["stations"]).exists():
        stations = pd.read_csv(root / files["stations"])
    legacy = meta.get("files", {}).get("legacy_scenarios")
    net = Network(name=meta.get("name", root.name), root=root, period=int(meta["period"]),
                  events=read_events(root / files["events"]),
                  processes=read_processes(root / files["processes"]),
                  stations=stations, categories=list(meta.get("categories", {}).items()),
                  headways=meta.get("headways", {}),
                  legacy_scenarios=root / legacy if legacy else None,
                  description=meta.get("description", ""))
    if validate:
        for w in net.validate():
            warnings.warn(f"{net.name}: {w}")
    return net


def list_networks() -> list[str]:
    return sorted(p.parent.name for p in NETWORKS.glob("*/network.toml"))
