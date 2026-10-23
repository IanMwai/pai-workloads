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
    completed = tmp_path / "run_a"
    completed.mkdir()
    (completed / "manifest.json").write_text(json.dumps({"status": "completed"}))
    path.with_name("camp.log.jsonl").write_text(json.dumps({"name": "a", "exit": 0, "ended": "2026-10-19T00:00:00+00:00", "run_dir": str(completed)}) + "\n")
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


def test_resume_does_not_trust_exit_zero_after_acquisition_failure(tmp_path):
    run = tmp_path/'run'; run.mkdir()
    record = {'exit': 0, 'run_dir': str(run)}
    for status in ('error', 'running'):
        (run/'manifest.json').write_text(json.dumps({'status': status}))
        assert not c.previous_success(record)
    (run/'manifest.json').write_text(json.dumps({'status': 'completed'}))
    assert c.previous_success(record)
    (run/'manifest.json').write_text(json.dumps({'status': 'completed', 'workload_exit_code': 2}))
    assert not c.previous_success(record)
    assert not c.previous_success({'exit': 0, 'run_dir': str(tmp_path/'missing')})


def test_run_one_reconciles_manifest_with_subprocess_exit(tmp_path, monkeypatch):
    import io
    run = tmp_path/'run'; run.mkdir()
    (run/'manifest.json').write_text(json.dumps({'status': 'error', 'error': 'DAQ overrun'}))
    class FakeProcess:
        stdout = [f'[INFO] Run directory: {run}\n']
        def wait(self): return 0
    monkeypatch.setattr(c.subprocess, 'Popen', lambda *a, **kw: FakeProcess())
    campaign = {'pipeline': str(tmp_path), 'servers': {}}
    log = io.StringIO()
    rec = c.run_one(campaign, {'name': 'bad', 'workload': 'sleep 1'}, {}, log)
    assert rec['exit'] == 1 and rec['acquisition_status'] == 'error'
    assert json.loads(log.getvalue())['exit'] == 1


def test_trace_campaign_stops_after_acquisition_error(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path, [{'name': 'a', 'workload': 'sleep 1'}, {'name': 'b', 'workload': 'sleep 1'}])
    data = json.loads(path.read_text()); data['stop_on_acquisition_error'] = True
    path.write_text(json.dumps(data))
    attempted = []
    def run_one(campaign, run, env, log):
        attempted.append(run['name'])
        return {'exit': 1, 'acquisition_status': 'error'}
    monkeypatch.setattr(c, 'run_one', run_one)
    assert c.main(['run', str(path)]) == 2
    assert attempted == ['a']
    out = capsys.readouterr().out
    assert 'stopping campaign' in out and '1 not attempted' in out


def _staged(tmp_path, monkeypatch):
    monkeypatch.delenv('PAI_CAMPAIGN_LOGS', raising=False)
    path = _write(tmp_path, [{'name': 'short', 'stage': '1m', 'workload': 'sleep 60'},
                             {'name': 'middle', 'stage': '5m', 'workload': 'sleep 300'},
                             {'name': 'long', 'stage': '24h', 'workload': 'sleep 86400'}])
    data = json.loads(path.read_text())
    data.update(one_stage_at_a_time=True, stop_on_failure=True)
    path.write_text(json.dumps(data))
    return path


def test_staged_campaign_advances_one_stage_per_invocation(tmp_path, monkeypatch):
    path = _staged(tmp_path, monkeypatch)
    attempted = []
    def run_one(campaign, run, env, log):
        attempted.append(run['name'])
        folder = tmp_path/run['name']; folder.mkdir(exist_ok=True)
        (folder/'manifest.json').write_text(json.dumps({'status': 'completed'}))
        rec = {'name': run['name'], 'exit': 0, 'run_dir': str(folder), 'acquisition_status': 'completed'}
        log.write(json.dumps(rec)+'\n'); log.flush()
        return rec
    monkeypatch.setattr(c, 'run_one', run_one)
    assert c.main(['run', str(path)]) == 0
    assert attempted == ['short']
    assert c.main(['run', str(path)]) == 0
    assert attempted == ['short', 'middle']
    assert c.main(['run', str(path), '--all-stages']) == 0
    assert attempted == ['short', 'middle', 'long']


def test_long_stage_requires_successful_earlier_stages(tmp_path, monkeypatch, capsys):
    path = _staged(tmp_path, monkeypatch)
    monkeypatch.setattr(c, 'run_one', lambda *a, **kw: pytest.fail('skipped earlier stages'))
    assert c.main(['run', str(path), '--stage', '24h']) == 2
    assert 'finish earlier stages first' in capsys.readouterr().out
    assert c.main(['run', str(path), '--stage', '24h', '--dry-run']) == 0
    assert 'long' in capsys.readouterr().out


def test_unknown_stage_fails_instead_of_silently_doing_nothing(tmp_path, monkeypatch, capsys):
    path = _staged(tmp_path, monkeypatch)
    assert c.main(['run', str(path), '--stage', 'bogus']) == 2
    assert 'choose: 1m, 5m, 24h' in capsys.readouterr().out


def test_workload_failure_stops_all_stage_mode(tmp_path, monkeypatch):
    path = _staged(tmp_path, monkeypatch)
    attempted = []
    def run_one(campaign, run, env, log):
        attempted.append(run['name'])
        return {'exit': 2, 'acquisition_status': 'completed'}
    monkeypatch.setattr(c, 'run_one', run_one)
    assert c.main(['run', str(path), '--all-stages']) == 2
    assert attempted == ['short']


def test_ramp_campaign_covers_duration_ladder_without_trace_parsing():
    from pai_workloads import nhpp_load
    path = Path(__file__).resolve().parents[1]/'campaigns/gamma2-ramp.yaml'
    camp = c.load_campaign(path)
    assert camp['one_stage_at_a_time'] is True and camp['stop_on_failure'] is True
    assert camp['gpu_index'] == 1 and camp['stop_on_acquisition_error'] is True
    expected = [('1m',60), ('5m',300), ('10m',600), ('30m',1800), ('1h',3600),
                ('3h',10800), ('6h',21600), ('12h',43200), ('24h',86400)]
    assert [(run['stage'],run['workload_seconds']) for run in camp['runs']] == expected
    assert len({run['name'] for run in camp['runs']}) == 9
    trace_names = {r['name'] for r in c.load_campaign(path.with_name('gamma2-traces.yaml'))['runs']}
    for run in camp['runs']:
        assert run['name'] not in trace_names
        cmd = c.expand_workload(run, camp['servers'][run['server']])
        args = nhpp_load.build_parser().parse_args(cmd[1:])
        assert args.trace is None and args.compress == 1
        assert args.hours*3600 == pytest.approx(run['workload_seconds'])
        assert args.base_rate == args.peak_rate == .2
        assert args.prompt_tokens == 256 and args.max_tokens == 128 and args.max_inflight == 4


def test_ramp_default_dry_run_prints_one_minute_without_loading_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('PAI_CAMPAIGN_LOGS', raising=False)
    path = Path(__file__).resolve().parents[1]/'campaigns/gamma2-ramp.yaml'
    monkeypatch.setattr(c.subprocess, 'run', lambda *a, **kw: pytest.fail('unexpected trace preflight'))
    monkeypatch.setattr(c.subprocess, 'Popen', lambda *a, **kw: pytest.fail('started measurement'))
    assert c.main(['run',str(path),'--dry-run','--log-dir',str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'stage 1m' in out and 'g2_ramp_qwen7b_steady_1m' in out
    assert 'g2_ramp_qwen7b_steady_24h' not in out


def test_server_startup_failure_stops_progressive_campaign(tmp_path, monkeypatch):
    path = _staged(tmp_path, monkeypatch)
    data = json.loads(path.read_text())
    data['servers'] = {'model': {'command':'test-server', 'url':'http://127.0.0.1:8001/v1'}}
    for run in data['runs']: run['server'] = 'model'
    path.write_text(json.dumps(data))
    started = []
    def fail(*a):
        started.append(True)
        raise RuntimeError('startup failed')
    monkeypatch.setattr(c.Server, 'start', fail)
    monkeypatch.setattr(c, 'run_one', lambda *a, **kw: pytest.fail('started workload'))
    assert c.main(['run',str(path),'--all-stages']) == 2
    assert len(started) == 1


def test_stage_duration_is_forwarded_to_controller():
    command = c.pai_command({'pipeline':'.'}, {'name':'three','workload_seconds':10800}, ['sleep','10800'])
    assert command[command.index('--workload-seconds')+1]=='10800'
    assert command.index('--workload-seconds') < command.index('--')


def test_unverified_export_cannot_resume_as_success(tmp_path):
    run=tmp_path/'run';run.mkdir()
    (run/'manifest.json').write_text(json.dumps({'status':'completed','supervision':{'forced':False},'storage':{'status':'pending'}}))
    assert not c.previous_success({'exit':0,'run_dir':str(run)})


def test_interrupted_campaign_stops_owned_controller_and_logs_failure(tmp_path,monkeypatch):
    import io
    class Proc:
        pid=123456
        stdout=iter([])
        calls=0
        def wait(self,timeout=None):
            self.calls+=1
            if timeout is None: raise KeyboardInterrupt
            return 130
        def poll(self):return None
    proc=Proc(); killed=[]
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**kw:proc)
    monkeypatch.setattr(c.os,'killpg',lambda *args:killed.append(args))
    log=io.StringIO()
    record=c.run_one({'pipeline':str(tmp_path),'servers':{}},{'name':'test','workload':'sleep 3600'}, {},log)
    assert record['exit']==130 and killed==[(proc.pid,c.signal.SIGTERM)]
    assert json.loads(log.getvalue())['exit']==130
