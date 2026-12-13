"""Reservation, non-fatal cleanup, narrowed fingerprints, server groups."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from pai_workloads import campaign as c
from pai_workloads import housekeeping, provenance
from pai_workloads import research_assets as assets


def _write(tmp_path, runs, servers=None, **extra):
    data = {"pipeline": str(tmp_path / "pipe"), "cooldown_sec": 0, "servers": servers or {}, "runs": runs}
    data.update(extra)
    path = tmp_path / "camp.json"
    path.write_text(json.dumps(data))
    return path


def _completed_run_one(tmp_path, seen):
    def run_one(campaign, run, env, log):
        seen.append((run["name"], dict(env)))
        folder = tmp_path / run["name"]
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps({"status": "completed"}))
        rec = {"name": run["name"], "exit": 0, "run_dir": str(folder), "acquisition_status": "completed"}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        return rec
    return run_one


class FakePai:
    def __init__(self, refuse=False):
        self.calls, self.refuse = [], refuse

    def __call__(self, *args):  # stored on the class as an instance: not bound
        self.calls.append(args)
        if self.refuse and args[0] == "set":
            return SimpleNamespace(returncode=1, stdout="", stderr="[ERROR] Already reserved: other (bob)")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


# --------------------------------------------------------------------------- reservation

def test_campaign_reserves_passes_token_and_clears(tmp_path, monkeypatch):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "sleep 1", "workload_seconds": 60},
                             {"name": "b", "workload": "sleep 1", "workload_seconds": 60}])
    fake = FakePai()
    monkeypatch.setattr(c.Reservation, "_pai", fake)
    seen = []
    monkeypatch.setattr(c, "run_one", _completed_run_one(tmp_path, seen))
    assert c.main(["run", str(path)]) == 0
    sets = [a for a in fake.calls if a[0] == "set"]
    token = sets[0][sets[0].index("--token") + 1]
    assert "--hours" in sets[0] and "--pid" in sets[0]
    assert len(sets) == 2  # refreshed before the second run
    assert all(env["PAI_RESERVATION_TOKEN"] == token for _, env in seen)
    assert all(env.get("PAI_WORKLOAD_VERSION") for _, env in seen)
    assert fake.calls[-1] == ("clear", "--token", token)


def test_campaign_refuses_when_machine_reserved_by_someone_else(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "sleep 1"}])
    monkeypatch.setattr(c.Reservation, "_pai", FakePai(refuse=True))
    monkeypatch.setattr(c, "run_one", lambda *a: pytest.fail("must not start"))
    assert c.main(["run", str(path)]) == 2
    out = capsys.readouterr().out
    assert "Already reserved" in out and "nothing started" in out


def test_old_pipeline_without_reserve_only_warns(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "sleep 1"}])
    monkeypatch.setattr(c.Reservation, "_pai", lambda self, *a: SimpleNamespace(
        returncode=2, stdout="", stderr="pai: error: argument command: invalid choice: 'reserve'"))
    seen = []
    monkeypatch.setattr(c, "run_one", _completed_run_one(tmp_path, seen))
    assert c.main(["run", str(path)]) == 0
    assert seen and "no `pai reserve`" in capsys.readouterr().out


# --------------------------------------------------------------------------- cleanup

def test_failed_spool_cleanup_warns_and_continues(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "sleep 1"}, {"name": "b", "workload": "sleep 1"}],
                  reclaim_verified_spool=True, stop_on_failure=True)
    monkeypatch.setattr(c.Reservation, "_pai", FakePai())
    def broken(records):
        raise housekeeping.CleanupFailed("a: timed out after 12 seconds")
    monkeypatch.setattr(housekeeping, "reclaim_spools", broken)
    seen = []
    monkeypatch.setattr(c, "run_one", _completed_run_one(tmp_path, seen))
    assert c.main(["run", str(path)]) == 0
    assert [name for name, _ in seen] == ["a", "b"]
    assert "WARNING: verified spool cleanup failed" in capsys.readouterr().out


def test_reclaim_tries_every_run_and_reports_failures_together(tmp_path, monkeypatch):
    records = []
    for i in range(3):
        d = tmp_path / f"r{i}"
        d.mkdir()
        assets.write_json(d / "manifest.json", {"status": "completed", "archive_status": "archived_verified"})
        records.append({"run_dir": str(d)})
    calls = []
    def run(command, **kw):
        calls.append(command)
        assert kw["timeout"] >= 1800
        if command[-1].endswith("r0"):
            raise subprocess.TimeoutExpired(command, kw["timeout"])
    monkeypatch.setattr(housekeeping.subprocess, "run", run)
    with pytest.raises(housekeeping.CleanupFailed, match="r0"):
        housekeeping.reclaim_spools(records)
    assert len(calls) == 3
    assert [r.get("spool_reclaimed") for r in records] == [None, True, True]


# --------------------------------------------------------------------------- fingerprint

def _research(tmp_path):
    pipe = tmp_path / "pipe"
    (pipe / "configs").mkdir(parents=True)
    (pipe / "configs" / "research.yaml").write_text("raw power")
    hw = pipe / "gpu_power_monitor"
    hw.mkdir()
    for name in ("acquisition.py", "cli.py", "globus_push.py", "remote.py"):
        (hw / name).write_text(f"# {name}\n")
    assets.write_json(tmp_path / "assets.lock.json", {})
    (tmp_path / "gpu-map.json").write_text(json.dumps(
        {"verified": True, "gpus": {"1": {"uuid": "GPU-1", "daq_label": "GPU2"}}}))
    camp = {"pipeline": str(pipe), "research_assets": str(tmp_path), "gpu_map": str(tmp_path / "gpu-map.json"),
            "servers": {}}
    run = {"config": "research.yaml", "gpu_indices": [1], "workload_seconds": 60}
    return camp, run, hw


def test_fingerprint_ignores_cli_and_archiving_but_tracks_acquisition(tmp_path):
    camp, run, hw = _research(tmp_path)
    before = provenance.fingerprint(camp, run)
    (hw / "cli.py").write_text("# a better runs list\n")
    (hw / "globus_push.py").write_text("# clearer messages\n")
    assert provenance.fingerprint(camp, run) == before
    (hw / "acquisition.py").write_text("# changed sampling\n")
    assert provenance.fingerprint(camp, run) != before


def test_trust_previous_accepts_v1_successes_only_when_asked(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    camp, run, _ = _research(tmp_path)
    done = tmp_path / "done"
    done.mkdir()
    (done / "manifest.json").write_text(json.dumps({"status": "completed"}))
    path = _write(tmp_path, [dict(run, name="a", workload="sleep 1")], research_assets=camp["research_assets"],
                  gpu_map=camp["gpu_map"])
    path.with_name("camp.log.jsonl").write_text(json.dumps(
        {"name": "a", "exit": 0, "run_dir": str(done), "fingerprint": "v1-hash-of-everything"}) + "\n")
    monkeypatch.setattr("pai_workloads.research.preflight", lambda *a, **k: None)
    assert c.main(["run", str(path), "--dry-run"]) == 0
    assert "skip a" not in capsys.readouterr().out
    assert c.main(["run", str(path), "--dry-run", "--trust-previous"]) == 0
    assert "skip a" in capsys.readouterr().out


# --------------------------------------------------------------------------- server groups

GROUP = {"instances": 4, "gpu_indices": [0, 1, 2, 3], "base_port": 8001,
         "command": "vllm serve m --port {port}", "url": "http://127.0.0.1:{port}/v1"}


def test_server_group_expands_ports_gpus_and_url_flags(tmp_path):
    path = _write(tmp_path, [{"name": "a", "server": "x4", "workload": "nhpp-load {server.url_flags} --hours 1"}],
                  servers={"x4": GROUP})
    camp = c.load_campaign(path)
    instances = c.server_instances("x4", camp["servers"]["x4"])
    assert [s["port"] for _, s in instances] == [8001, 8002, 8003, 8004]
    assert instances[2][1]["command"].endswith("--port 8003") and instances[2][1]["gpu_indices"] == [2]
    workload = c.expand_workload(camp["runs"][0], camp["servers"]["x4"])
    assert workload == ["nhpp-load"] + sum([["--url", f"http://127.0.0.1:{p}/v1"] for p in range(8001, 8005)], []) \
        + ["--hours", "1"]
    layout = c.server_layout("x4", camp["servers"]["x4"])
    assert [row["gpu_index"] for row in layout] == [0, 1, 2, 3]


def test_server_group_needs_one_gpu_per_instance(tmp_path):
    with pytest.raises(SystemExit):
        c.load_campaign(_write(tmp_path, [{"name": "a", "workload": "x"}],
                               servers={"x4": dict(GROUP, gpu_indices=[0, 1])}))


def test_server_group_launches_all_before_waiting_and_pins_gpus(tmp_path):
    servers = c.build_servers({"servers": {"x4": GROUP}}, {"PATH": "/bin"})
    group = servers["x4"]
    assert isinstance(group, c.ServerGroup)
    assert [m.env["CUDA_VISIBLE_DEVICES"] for m in group.members] == ["0", "1", "2", "3"]
    events = []
    for member in group.members:
        member.launch = lambda log_dir, m=member: events.append(("launch", m.name)) or True
        member.wait_ready = lambda m=member: events.append(("wait", m.name))
        member.stop = lambda m=member: events.append(("stop", m.name))
    group.start(tmp_path)
    assert [e[0] for e in events] == ["launch"] * 4 + ["wait"] * 4


def test_single_server_unchanged(tmp_path):
    servers = c.build_servers({"servers": {"s": {"command": "true", "url": "http://x/v1"}}}, {})
    assert isinstance(servers["s"], c.Server)


def test_azure4_campaign_parses_with_four_servers_and_stages():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    camp = c.load_campaign(repo / "campaigns" / "gamma2-azure4.yaml")
    assert [r["stage"] for r in camp["runs"]].count("calibrate") == 4
    assert all(r["gpu_indices"] == [0, 1, 2, 3] for r in camp["runs"])
    assert all(r.get("test") for r in camp["runs"] if r["stage"] == "calibrate")
    workload = c.expand_workload(camp["runs"][-1], camp["servers"]["qwen7b_x4"])
    assert workload.count("--url") == 4 and "http://127.0.0.1:8004/v1" in workload
    names = [r["name"] for r in camp["runs"]]
    assert len(set(names)) == len(names)


def test_plain_campaign_run_can_choose_its_own_gpus(tmp_path, monkeypatch):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "one", "workload": "sleep 1"},
                             {"name": "all", "workload": "sleep 1", "gpu_index": "0,1,2,3"},
                             {"name": "pair", "workload": "sleep 1", "gpu_index": [0, 2]}], gpu_index=1)
    monkeypatch.setattr(c.Reservation, "_pai", FakePai())
    seen = []
    monkeypatch.setattr(c, "run_one", _completed_run_one(tmp_path, seen))
    assert c.main(["run", str(path)]) == 0
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in seen] == ["1", "0,1,2,3", "0,2"]


def test_burn_calibration_campaign_parses():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    camp = c.load_campaign(repo / "campaigns" / "gamma2-burn-cal.yaml")
    names = [r["name"] for r in camp["runs"]]
    assert len(set(names)) == len(names)
    for run in camp["runs"]:
        assert "--gpus" not in c.pai_command(camp, run, ["x"])  # every DAQ channel is measured
        assert run["gpu_index"] == "0,1,2,3"


# --------------------------------------------------------------------------- pause and resume

def _pausable(tmp_path, monkeypatch, runs):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    monkeypatch.setattr(c, "PAUSE_POLL_SEC", 0.01)
    path = _write(tmp_path, runs)
    fake = FakePai()
    monkeypatch.setattr(c.Reservation, "_pai", fake)
    return path, fake


def _later(seconds, fn):
    import threading
    timer = threading.Timer(seconds, fn)
    timer.start()
    return timer


def test_pause_after_current_run_then_resume_when_daq_free(tmp_path, monkeypatch, capsys):
    path, fake = _pausable(tmp_path, monkeypatch, [{"name": "a", "workload": "x"}, {"name": "b", "workload": "x"}])
    busy = ["someone's short run", None]
    monkeypatch.setattr(c, "daq_busy", lambda campaign, env: busy.pop(0) if busy else None)
    seen, inner = [], _completed_run_one(tmp_path, [])

    def run_one(campaign, run, env, log):
        seen.append(run["name"])
        if run["name"] == "a":  # someone pauses while the first run is going
            assert c.main(["pause", str(path), "--reason", "short check"]) == 0
            _later(0.2, lambda: c.main(["resume", str(path)]))
        return inner(campaign, run, env, log)

    monkeypatch.setattr(c, "run_one", run_one)
    assert c.main(["run", str(path)]) == 0
    assert seen == ["a", "b"]
    actions = [call[0] for call in fake.calls]
    assert actions.index("pause") < actions.index("resume") < len(actions) - 1
    pause_call = next(call for call in fake.calls if call[0] == "pause")
    assert "short check" in pause_call
    out = capsys.readouterr().out
    assert "will pause after" not in out or "a" in out
    assert "paused by" in out and "waiting for someone's short run to finish" in out
    events = [json.loads(line).get("event") for line in path.with_name("camp.log.jsonl").read_text().splitlines()]
    assert events.count("paused") == 1 and events.count("resumed") == 1
    control = c.Control(tmp_path, "camp")
    assert not control.runner.exists() and not control.pause.exists()


def test_pause_now_redoes_the_stopped_run(tmp_path, monkeypatch):
    path, fake = _pausable(tmp_path, monkeypatch, [{"name": "a", "workload": "x"}, {"name": "b", "workload": "x"}])
    monkeypatch.setattr(c, "daq_busy", lambda campaign, env: None)
    seen, inner = [], _completed_run_one(tmp_path, [])

    def run_one(campaign, run, env, log):
        seen.append(run["name"])
        if len(seen) == 1:
            c.Control.write(c.Control(tmp_path, "camp").pause, {"by": "ian", "now": True, "reason": "urgent"})
            _later(0.1, lambda: c.main(["resume", str(path)]))
            rec = {"name": "a", "exit": 1, "stopped_for_pause": True, "acquisition_status": "error"}
            log.write(json.dumps(rec) + "\n")
            return rec
        return inner(campaign, run, env, log)

    monkeypatch.setattr(c, "run_one", run_one)
    data = json.loads(path.read_text()); data["stop_on_failure"] = True; path.write_text(json.dumps(data))
    assert c.main(["run", str(path)]) == 0  # the stopped run is not a failure
    assert seen == ["a", "a", "b"]


def test_pause_watcher_stops_the_run_on_now(tmp_path, monkeypatch):
    import subprocess, sys, threading
    monkeypatch.setattr(c, "PAUSE_POLL_SEC", 0.01)
    pause = tmp_path / "camp.pause.json"
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    flag, stop = {}, threading.Event()
    watcher = threading.Thread(target=c._pause_watcher, args=(proc, pause, flag, stop))
    watcher.start()
    c.Control.write(pause, {"by": "ian", "now": False})  # an ordinary pause leaves the run alone
    import time; time.sleep(0.1)
    assert proc.poll() is None
    c.Control.write(pause, {"by": "ian", "now": True})
    assert proc.wait(timeout=5) != 0 and flag["stopped"]
    stop.set(); watcher.join(1)


def test_pause_command_checks_campaign_and_confirms_now(tmp_path, monkeypatch, capsys):
    import datetime as dt, os
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "x"}])
    assert c.main(["pause", str(path)]) == 1
    assert "not running" in capsys.readouterr().out
    control = c.Control(tmp_path, "camp")
    c.Control.write(control.runner, {"pid": os.getpid()})
    started = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).isoformat()
    c.Control.write(control.current, {"name": "long_24h", "started": started, "expected_end": None})
    assert c.main(["pause", str(path), "--now"]) == 1
    out = capsys.readouterr().out
    assert "long_24h after 5.0 h" in out and not control.pause.exists()
    assert c.main(["pause", str(path), "--now", "--yes", "--reason", "urgent"]) == 0
    assert c.Control.read(control.pause)["now"] is True
    assert c.main(["resume", str(path)]) == 0 and not control.pause.exists()
    assert c.main(["resume", str(path)]) == 1


def test_pause_now_end_to_end_with_a_fake_pai(tmp_path, monkeypatch):
    """Real run_one and watcher: a `pai` that sleeps is stopped by pause --now and redone."""
    import os, stat, sys
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    monkeypatch.setattr(c, "PAUSE_POLL_SEC", 0.02)
    bin_dir = tmp_path / "bin"; bin_dir.mkdir()
    attempts = tmp_path / "attempts"
    fake = bin_dir / "pai"
    fake.write_text(f"""#!{sys.executable}
import json, os, pathlib, sys, time
if sys.argv[1] != "hardware":
    print("{{}}"); sys.exit(0)        # reserve / status --json
n = len(list(pathlib.Path({str(attempts)!r}).glob("*"))) if pathlib.Path({str(attempts)!r}).exists() else 0
pathlib.Path({str(attempts)!r}).mkdir(exist_ok=True); (pathlib.Path({str(attempts)!r}) / str(n)).touch()
run = pathlib.Path({str(tmp_path)!r}) / f"run{{n}}"; run.mkdir()
print(f"[INFO] Run directory: {{run}}", flush=True)
if n == 0:
    time.sleep(30)                        # the long run that gets paused
(run / "manifest.json").write_text(json.dumps({{"status": "completed"}}))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "pipe").mkdir()
    path = _write(tmp_path, [{"name": "a", "workload": "x"}], stop_on_failure=True)
    control = c.Control(tmp_path, "camp")

    def request_now():
        while not control.current.exists():
            import time; time.sleep(0.01)
        c.Control.write(control.pause, {"by": "ian", "now": True})
        _later(0.3, lambda: c.main(["resume", str(path)]))

    _later(0.05, request_now)
    assert c.main(["run", str(path)]) == 0
    assert sorted(p.name for p in attempts.iterdir()) == ["0", "1"]
    records = [json.loads(line) for line in path.with_name("camp.log.jsonl").read_text().splitlines()]
    assert records[0]["stopped_for_pause"] and records[-1]["exit"] == 0
