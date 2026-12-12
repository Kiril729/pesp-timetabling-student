"""Regression tests: numbers that must not change (MATLAB-identical mode included)."""
import numpy as np
import pandas as pd
import pytest

from pesptt.config import load_config
from pesptt.experiment import run
from pesptt.network import NetworkError, load_network
from pesptt import pesplib


def _run(cfg_file, tmp_path, *sets):
    cfg = load_config(cfg_file, [f"output.dir={tmp_path}", "output.plot=false", *sets])
    return run(cfg, quiet=True)


def test_network_loads():
    net = load_network("den_haag_utrecht")
    assert len(net.events) == 144 and len(net.processes) == 524
    assert len(net.chains()) == 8 and net.is_linear()
    assert net.validate() == []


def test_q1a_matlab_identical(tmp_path):
    s = _run("configs/q1a.toml", tmp_path, "robustness.scenarios=\"legacy\"",
             "robustness.matlab_compat=true")
    assert s["objval"] == 0 and s["RobustCost"] == 963 and s["supp_run"] == 760


def test_generated_scenarios_are_keyed(tmp_path):
    s = _run("configs/q1a.toml", tmp_path)
    assert s["objval"] == 0 and s["processes_rolled_out"] > 1705


def test_invalid_network_is_rejected(tmp_path):
    net = load_network("den_haag_utrecht")
    net.processes.loc[0, "to_event_id"] = 9999
    with pytest.raises(NetworkError):
        net.validate()


@pytest.mark.parametrize("name", ["R1L1", "BL2"])
def test_pesplib_best_known(name):
    inst = pesplib.load_instance(name)
    sp = pesplib.best_solution_path(name)
    ev = pesplib.evaluate(inst, pesplib.load_solution(sp))
    assert ev["objective"] == int(sp.stem.rsplit("-", 1)[1])
    assert ev["bound_violations"] == 0 and ev["periodic_violations"] == 0


def test_headway_rule_reproduces_data():
    from pesptt.edits import headway_processes
    net = load_network("den_haag_utrecht")
    hw = headway_processes(net.events, net.events["event_id"], 120, 180)
    inf = net.processes[net.processes["process_type"] == "infra"]
    key = ["from_event_id", "to_event_id", "mindur"]
    assert set(map(tuple, hw[key].astype(int).values)) == set(map(tuple, inf[key].astype(int).values))


def test_add_freight_train():
    from pesptt.edits import add_train, set_headways
    net = load_network("den_haag_utrecht")
    spec = {"line": "F1", "route": ["Gd", "Gdg", "Wd", "Vtn", "Utt", "Ut"],
            "run": [166, 605, 362, 117, 344]}
    ev, pr, log = add_train(net.events, net.processes, spec, 120, 180)
    assert (log["events"], log["processes"], log["headways"]) == (10, 9, 64)
    pr2 = set_headways(ev, pr, 90, 120)
    assert set(pr2.loc[pr2["process_type"] == "infra", "mindur"]) == {90, 120}
