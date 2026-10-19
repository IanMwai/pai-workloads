import argparse
import importlib.util
from pathlib import Path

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
