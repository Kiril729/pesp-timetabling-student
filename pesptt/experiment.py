"""Run a timetabling experiment from a config file (Python version of main_TT.m).

    python3 run.py configs/q1a.toml
    python3 run.py configs/q1c.toml --set weights.infra=0.1 --set timetable.T=1800
    python3 run.py configs/q4b_sweep.toml          # runs the [sweep] grid

Results go to out/<name>/ (sweeps: one subfolder per grid point and sweep.csv).
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import warnings

import pandas as pd

from .bounds import add_bounds
from .edits import add_train, set_headways
from .config import ROOT, Config, apply_network_edits, load_config
from .model import solve_pesp
from .network import load_network
from .propagation import robustness_eval
from . import scenarios as scen

SUPP_TYPES = ("run", "dwell", "connection", "turnaround")


def _show(path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def prepare(cfg: Config):
    """Network, bounded processes (with config edits) and period for a config."""
    net = load_network(cfg.network)
    T = cfg.timetable.T or net.period
    tt = cfg.timetable
    ev, pr, train_log = net.events, net.processes, []
    hw = {"dep": tt.headway_dep or net.headways.get("dep", 120),
          "arr": tt.headway_arr or net.headways.get("arr", 180)}
    for spec in cfg.trains:
        ev, pr, log = add_train(ev, pr, spec, hw["dep"], hw["arr"])
        train_log.append(log)
    if tt.headway_dep or tt.headway_arr:
        pr = set_headways(ev, pr, tt.headway_dep, tt.headway_arr)
    if train_log or tt.headway_dep or tt.headway_arr:
        net = dataclasses.replace(net, events=ev, processes=pr)
    processes = add_bounds(net.processes, tt.min_rt_supp, tt.max_rt_supp, tt.max_dwell_buffer, T,
                           matlab_compat=True)  # the add_maxdur_v4 quirks have no effect here
    processes, edits = apply_network_edits(cfg, net.events, processes)
    return net, processes, train_log + edits, T


def run(cfg: Config, quiet: bool = False) -> dict:
    """Solve the PESP and evaluate robustness for one configuration."""
    say = (lambda *a: None) if quiet else print
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cfg.dump(out / "config_resolved.json")

    net, processes, edits, T = prepare(cfg)
    if edits:
        pd.DataFrame(edits).to_csv(out / "network_edits.csv", index=False)
        say("network edits:")
        for e in edits:
            if e["action"] == "train":
                say(f"  train    {e['line']} {e['route']}: {e['events']} events, "
                    f"{e['processes']} processes, {e['headways']} headways"
                    + (f"  # {e['note']}" if e['note'] else ""))
                continue
            say(f"  {e['action']:8s} {e['type']:10s} {e['from']:>4d} -> {e['to']:<4d} "
                f"[min,max] = {e['new']}" + (f"  (was {e['old']})" if 'old' in e else "")
                + (f"  # {e['note']}" if e['note'] else ""))

    sv = cfg.solver
    res = solve_pesp(net.events, processes, T, weights=dataclasses.asdict(cfg.weights),
                     time_limit=sv.time_limit, mip_gap=sv.mip_gap, verbose=sv.verbose,
                     threads=sv.threads or None,
                     random_seed=None if sv.random_seed < 0 else sv.random_seed,
                     tie_break=sv.tie_break, tie_break_cap=sv.tie_break_cap,
                     tie_break_tol=sv.tie_break_tol)
    summary = {"name": cfg.name, "network": cfg.network, "T": T, "status": res["status"],
               "objval": res.get("objval"), "gap": res["gap"], "cpu_s": round(res["runtime"], 2)}
    if "tie_break_value" in res:
        summary["tie_break_value"] = res["tie_break_value"]
    say(f"[{cfg.name}] PESP: {res['status']}, objective {res.get('objval')}, "
        f"{res['runtime']:.1f} s" + (f", tie-break ({sv.tie_break}) value "
                                     f"{res.get('tie_break_value')}" if sv.tie_break != "none" else ""))
    if res.get("objval") is None:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    pr = res["processes"]
    pr["supplement"] = pr["scheddur"] - pr["techdur"]
    for t in SUPP_TYPES:
        summary[f"supp_{t}"] = float(pr.loc[pr["process_type"] == t, "supplement"].sum())
    # efficiency: passenger-relevant supplements only (turnaround has weight 0
    # in the base objective, so its value is arbitrary among optimal timetables)
    summary["supp_total"] = sum(summary[f"supp_{t}"] for t in ("run", "dwell", "connection"))
    say("  supplements vs technical minimum (s): " +
        ", ".join(f"{t} {summary['supp_' + t]:.0f}" for t in SUPP_TYPES))

    res["events"].to_csv(out / "timetable_events.csv", index=False)
    pr.to_csv(out / "timetable_processes.csv", index=False)
    if cfg.output.plot:
        from .plot_td import plot_td
        plot_td(net, res["events"], T, out / "time_distance.png", title=f"{cfg.name}: ")

    if cfg.robustness.enabled:
        scenarios = get_scenarios(cfg, net)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rob = robustness_eval(res["events"], pr, scenarios, T, H=cfg.robustness.H,
                                  matlab_compat=cfg.robustness.matlab_compat,
                                  method=cfg.robustness.method)
        for c in caught:
            say(f"  warning: {c.message}")
        summary["RobustCost"] = rob["RobustCost"]
        summary["processes_rolled_out"] = len(rob["processesH"])
        summary["primary_delay_per_period"] = round(rob["DelayOutput"]["initialDelayPerPeriod"].mean())
        rob["DelayOutput"].to_csv(out / "delay_scenarios.csv", index=False)
        rob["Route"].to_csv(out / "delay_routes.csv", index=False)
        if cfg.output.plot:
            from .plot_delays import all_delay_plots
            all_delay_plots(rob, net, T, out, label=f"{cfg.name}: ")
        say(f"  RobustCost (mean delay per period of {T // 60} min): {rob['RobustCost']} s")
    say(f"  supp_total (run + dwell + connection): {summary['supp_total']:.0f} s")

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    say(f"  results: {_show(out)}/")
    return summary


def get_scenarios(cfg: Config, net):
    """Legacy positional scenarios, or keyed ones (generated once, then reused)."""
    rb = cfg.robustness
    if rb.scenarios == "legacy":
        if net.legacy_scenarios is None:
            raise ValueError(f"network '{cfg.network}' has no legacy scenarios")
        if not rb.matlab_compat:
            warnings.warn("legacy scenarios are position-based and were built for the "
                          "MATLAB rollout; set robustness.matlab_compat = true to match MATLAB")
        return scen.load_legacy(net.legacy_scenarios)[1]
    if rb.scenarios != "generated":
        raise ValueError(f"robustness.scenarios must be 'generated' or 'legacy', got '{rb.scenarios}'")
    d = cfg.disturbances
    path = d.path(rb.H, net.root.name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # always from the unedited network, so every config sees the same disturbances
        df = scen.generate(load_network(cfg.network), n=d.n, mu=d.mu, H=rb.H, seed=d.seed, types=tuple(d.types),
                           exclude_terminal_runs=d.exclude_terminal_runs, p=d.p)
        meta = {k: v for k, v in dataclasses.asdict(d).items() if k != "file"}
        scen.save(df, path, meta | {"H": rb.H, "network": net.root.name})
    return scen.load(path)


def run_sweep(cfg: Config) -> pd.DataFrame:
    keys = list(cfg.sweep)
    grid = list(itertools.product(*(cfg.sweep[k] for k in keys)))
    print(f"[{cfg.name}] sweep over {' x '.join(f'{k} ({len(cfg.sweep[k])})' for k in keys)}"
          f" = {len(grid)} runs")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(cfg.out_dir / "config_resolved.json")
    rows = []
    for vals in grid:
        tag = "__".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, vals))
        sub = cfg.with_values(dict(zip(keys, vals)), name=f"{cfg.name}/{tag}")
        s = run(sub, quiet=True)
        rows.append(dict(zip(keys, vals)) | s)
        print(f"  {tag:40s} {s['status'][:10]:10s} supp_total={s.get('supp_total', '-')!s:>7} "
              f"RobustCost={s.get('RobustCost', '-')}")
    df = pd.DataFrame(rows)
    df.to_csv(cfg.out_dir / "sweep.csv", index=False)
    if len(keys) == 2:
        from .plot_sweep import plot_sweep
        plot_sweep(df, keys[0], keys[1], cfg.out_dir / "sweep.png")
    print(f"  results: {_show(cfg.out_dir)}/sweep.csv")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="TOML config (default: built-in defaults)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a parameter, e.g. --set timetable.min_rt_supp=3")
    ap.add_argument("--no-sweep", action="store_true", help="ignore [sweep], run once")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if cfg.sweep and not a.no_sweep:
        run_sweep(cfg)
    else:
        run(cfg)


if __name__ == "__main__":
    main()
