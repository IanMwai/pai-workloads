import json
import os
import pytest
from pathlib import Path

from pai_workloads import campaign as c


def _write(tmp_path, runs, servers=None):
    data = {"pipeline": str(tmp_path / "pipe"), "gpu_index": 1, "cooldown_sec": 0,
            "servers": servers or {}, "runs": runs}
    path = tmp_path / "camp.json"
    path.write_text(json.dumps(data))
    return path


def test_load_and_expand(tmp_path):
    path = _write(tmp_path, [
        {"name": "a", "config": "long-run.yaml", "workload": "sleep 1"},
        {"name": "b", "server": "s", "workload": "nhpp-load --url {server.url} --hours 1"},
    ], servers={"s": {"command": "true", "url": "http://127.0.0.1:8001/v1"}})
    camp = c.load_campaign(path)
    run_b = camp["runs"][1]
    wl = c.expand_workload(run_b, camp["servers"]["s"])
    assert wl == ["nhpp-load", "--url", "http://127.0.0.1:8001/v1", "--hours", "1"]
    cmd = c.pai_command(camp, camp["runs"][0], ["sleep", "1"])
    assert cmd[:4] == ["pai", "hardware", "--name", "a"]
    assert cmd[cmd.index("--config") + 1].endswith(os.path.join("configs", "long-run.yaml"))
    assert cmd[-3:] == ["--", "sleep", "1"]


def test_rejects_unknown_server_and_duplicates(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        c.load_campaign(_write(tmp_path, [{"name": "a", "server": "nope", "workload": "x"}]))
    with pytest.raises(SystemExit):
        c.load_campaign(_write(tmp_path, [{"name": "a", "workload": "x"}, {"name": "a", "workload": "y"}]))


def test_dry_run_and_resume_skip(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS", raising=False)
    path = _write(tmp_path, [{"name": "a", "workload": "sleep 1"}, {"name": "b", "workload": "sleep 2"}])
    # a previous attempt completed "a"
    path.with_name("camp.log.jsonl").write_text(json.dumps({"name": "a", "exit": 0, "ended": "2026-10-19T00:00:00+00:00", "run_dir": "/x/a"}) + "\n")
    assert c.main(["run", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "skip a" in out and " b " in out and "CUDA_VISIBLE_DEVICES=1" in out
    assert c.main(["run", str(path), "--dry-run", "--rerun"]) == 0
    assert "skip a" not in capsys.readouterr().out


def test_campaign_file_in_repo_parses_and_plans(capsys):
    repo = Path(__file__).resolve().parents[1]
    camp = c.load_campaign(repo / "campaigns" / "gamma2-week1.yaml")
    names = [r["name"] for r in camp["runs"]]
    assert names[0] == "g2_idle_1h" and len(names) >= 6
    for run in camp["runs"]:
        server = camp["servers"].get(run.get("server")) if run.get("server") else None
        assert "{server" not in " ".join(c.expand_workload(run, server))


def test_log_directory_prefers_env_then_writable_dir(tmp_path, monkeypatch):
    camp = tmp_path / "c.yaml"; camp.write_text("runs: []")
    monkeypatch.setenv("PAI_CAMPAIGN_LOGS", str(tmp_path / "shared"))
    assert c.log_directory(None, camp) == tmp_path / "shared" and (tmp_path / "shared").is_dir()
    assert c.log_directory(str(tmp_path / "explicit"), camp) == tmp_path / "explicit"
    monkeypatch.delenv("PAI_CAMPAIGN_LOGS")
    assert c.log_directory(None, camp) == tmp_path


def test_trace_campaign_uses_distinct_names_and_explicit_replay():
    from pai_workloads import nhpp_load
    repo = Path(__file__).resolve().parents[1]
    camp = c.load_campaign(repo/'campaigns/gamma2-traces.yaml')
    old_names = {r['name'] for r in c.load_campaign(repo/'campaigns/gamma2-week1.yaml')['runs']}
    assert camp['preflight_traces'] is True and camp['gpu_index'] == 1
    assert len(camp['runs']) == 3
    for run in camp['runs']:
        assert run['name'] not in old_names
        command = c.expand_workload(run, camp['servers'][run['server']])
        args = nhpp_load.build_parser().parse_args(command[1:])
        assert args.trace_mode == 'replay' and args.day == 1 and args.hours == 24
        assert args.compress == 1 and args.rate_scale == 1 and args.context_tokens == 4096
        assert args.require_full_window and args.max_tokens is None


def test_campaign_preflight_failure_starts_no_server_or_measurement(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    path = _write(tmp_path, [{'name': 'a', 'workload': 'nhpp-load --trace missing.csv'},
                             {'name': 'b', 'workload': 'nhpp-load --trace also-missing.csv'}])
    data = json.loads(path.read_text()); data['preflight_traces'] = True
    path.write_text(json.dumps(data))
    checks = []
    def run(cmd, **kwargs):
        checks.append(cmd)
        return SimpleNamespace(returncode=2)
    monkeypatch.setattr(c.subprocess, 'run', run)
    monkeypatch.setattr(c.subprocess, 'Popen', lambda *a, **k: pytest.fail('started measurement'))
    monkeypatch.setattr(c.Server, 'start', lambda *a, **k: pytest.fail('started server'))
    assert c.main(['run', str(path)]) == 2
    assert len(checks) == 1 and '--dry-run' in checks[0] and '--require-full-window' in checks[0]
    assert 'no measurements started' in capsys.readouterr().out
    assert not path.with_name('camp.log.jsonl').exists()


def test_campaign_dry_run_preflights_all_selected_traces(tmp_path, monkeypatch):
    from types import SimpleNamespace
    path = _write(tmp_path, [{'name': 'a', 'workload': 'nhpp-load --trace a.csv'},
                             {'name': 'b', 'workload': 'nhpp-load --trace b.csv'}])
    data = json.loads(path.read_text()); data['preflight_traces'] = True
    path.write_text(json.dumps(data))
    checks = []
    monkeypatch.setattr(c.subprocess, 'run', lambda cmd, **kw: (checks.append(cmd) or SimpleNamespace(returncode=0)))
    monkeypatch.setattr(c.subprocess, 'Popen', lambda *a, **k: pytest.fail('started measurement'))
    assert c.main(['run', str(path), '--dry-run']) == 0
    assert len(checks) == 2
