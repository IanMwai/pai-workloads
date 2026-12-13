import argparse
import importlib.util
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "burn", Path(__file__).resolve().parents[1] / "pai_workloads" / "burn.py")
burn = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(burn)


def _ns(**kw):
    base = dict(pattern="step", hold=60.0, gap=30.0, cycles=3, minutes=10.0, seed=0)
    base.update(kw)
    return argparse.Namespace(**base)


def test_phase_plans():
    assert burn.phases(_ns()) == [("load", 60.0), ("idle", 30.0), ("load", 60.0), ("idle", 30.0), ("load", 60.0)]
    assert burn.phases(_ns(pattern="sustained")) == [("load", 600.0)]
    plan = burn.phases(_ns(pattern="burst"))
    assert len(plan) == 5 and all(1.0 <= d <= 30.0 for k, d in plan if k == "idle")


def test_dry_run_needs_no_torch(capsys):
    assert burn.main(["--pattern", "step", "--cycles", "2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "3 phases" in out and out.count("load") == 2


def _args(*argv):
    return burn.build_parser().parse_args(list(argv))


def test_staircase_loads_each_device_alone_then_all():
    plan = burn.build_plan(_args("--pattern", "staircase", "--devices", "0,1,2,3", "--hold", "120",
                                 "--gap", "60", "--lead-in", "30"))
    loads = [p["devices"] for p in plan if p["kind"] == "load"]
    assert loads == [[0], [1], [2], [3], [0, 1, 2, 3]]
    assert plan[0] == {"kind": "idle", "seconds": 30.0, "devices": [], "duty": 0.0, "power_limit_w": None}
    assert plan[-1]["kind"] == "load"
    assert sum(p["seconds"] for p in plan) == 30 + 4 * 180 + 120


def test_levels_by_duty_and_by_power_limit():
    duty = burn.build_plan(_args("--pattern", "levels", "--devices", "1", "--levels", "0.25,0.5,1", "--gap", "10"))
    assert [p["duty"] for p in duty if p["kind"] == "load"] == [0.25, 0.5, 1.0]
    assert [p["kind"] for p in duty] == ["load", "idle", "load", "idle", "load"]
    capped = burn.build_plan(_args("--pattern", "levels", "--power-limits", "150,280"))
    assert [p["power_limit_w"] for p in capped if p["kind"] == "load"] == [150.0, 280.0]
    assert all(p["duty"] == 1.0 for p in capped if p["kind"] == "load")


@pytest.mark.parametrize("argv", [
    ("--pattern", "levels"),
    ("--pattern", "levels", "--levels", "0.5", "--power-limits", "200"),
    ("--pattern", "levels", "--levels", "1.5"),
    ("--pattern", "step", "--levels", "0.5"),
    ("--devices", "0,0"),
    ("--duty", "0"),
])
def test_bad_plans_are_refused(argv):
    with pytest.raises(ValueError):
        burn.build_plan(_args(*argv))


def test_old_patterns_unchanged_by_default():
    plan = burn.build_plan(_args("--pattern", "step", "--cycles", "2", "--hold", "5", "--gap", "3"))
    assert [(p["kind"], p["seconds"], p["devices"]) for p in plan] == [("load", 5.0, [0]), ("idle", 3.0, []),
                                                                      ("load", 5.0, [0])]


def test_dry_run_shows_devices_and_duty(capsys):
    assert burn.main(["--pattern", "levels", "--devices", "0,2", "--levels", "0.5,1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "devices=0,2 duty=0.5" in out and "devices 0,2" in out


def test_smi_target_follows_cuda_visible_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert burn.smi_target(2) == "2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
    assert burn.smi_target(1) == "GPU-bbb"
    with pytest.raises(ValueError):
        burn.smi_target(2)


class FakeSmi:
    def __init__(self, fail_set=False):
        self.calls, self.fail_set = [], fail_set

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if "--query-gpu=power.limit" in cmd:
            return SimpleNamespace(stdout="280.00\n")
        if "--query-gpu=power.min_limit,power.max_limit" in cmd:
            return SimpleNamespace(stdout="100.00, 320.00\n")
        if self.fail_set:
            raise subprocess.CalledProcessError(4, cmd, stderr="Insufficient Permissions")
        return SimpleNamespace(stdout="")


def test_power_limits_prepare_apply_restore(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    smi = FakeSmi()
    limits = burn.PowerLimits([0, 1], run=smi)
    with pytest.raises(RuntimeError, match="100-320"):
        limits.prepare([50])
    limits.prepare([150, 280])
    assert limits.original == {0: 280.0, 1: 280.0}
    limits.apply(150)
    assert [c[-1] for c in smi.calls if "-pl" in c][-2:] == ["150", "150"]
    assert limits.restore() == []
    assert [c[-1] for c in smi.calls if "-pl" in c][-2:] == ["280", "280"]


def test_power_limits_refused_before_any_load(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    limits = burn.PowerLimits([0], run=FakeSmi(fail_set=True))
    with pytest.raises(RuntimeError, match="needs root"):
        limits.prepare()


def test_duty_cycle_loads_part_of_each_period():
    import threading

    class FakeTensor:
        device = "cuda:0"
        def __matmul__(self, other):
            time.sleep(0.002)
            return self
        def tanh(self):
            return self
    calls = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda dev: calls.append(time.monotonic())))
    start = time.monotonic()
    burn._load_device(fake_torch, FakeTensor(), start + 0.5, 0.3, 0.1, threading.Event())
    assert time.monotonic() - start < 0.8
    # Work happens only in the first ~30% of each 0.1 s period (plus one step of overrun).
    phases = [((t - start) % 0.1) for t in calls]
    assert calls and sum(p <= 0.05 for p in phases) / len(phases) > 0.9
