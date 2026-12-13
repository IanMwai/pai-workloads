import asyncio
import csv
import hashlib
import io
import json
from types import SimpleNamespace

import pytest

from pai_workloads import nhpp_load as nhpp
from pai_workloads import traces


def trace_file(tmp_path, rows, burst=False):
    path = tmp_path / 'input.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Timestamp', 'Request tokens', 'Response tokens', 'Model', 'Session ID', 'Log Type'] if burst
                        else ['TIMESTAMP', 'ContextTokens', 'GeneratedTokens'])
        writer.writerows(rows)
    return path


def arguments(path=None, *extra):
    return nhpp.build_parser().parse_args((['--trace', str(path)] if path else []) + list(extra))


def test_azure_replay_pairs_duplicate_times_and_zero_output(tmp_path):
    path = trace_file(tmp_path, [
        ['2024-05-10T18:00:00.1234567Z', 50, 100],
        ['2024-05-10T18:00:00.1234567Z', 90, 200],
        ['2024-05-10T18:01:00Z', 90, 0],
        ['2024-05-11T00:00:00Z', 10, 10],
    ])
    args = arguments(path)
    nhpp.plan(args)
    requests = args._requests
    assert len(requests) == 2
    assert requests[0]['planned_s'] == pytest.approx(64800.123456, abs=1e-6)
    assert requests[0]['planned_s'] == requests[1]['planned_s']
    assert [(r['prompt_tokens'], r['output_tokens']) for r in requests] == [(50, 100), (90, 200)]
    assert [r['source_row'] for r in requests] == [1, 2]
    assert args._trace_meta['source_failed_count'] == 1
    assert args._trace_meta['selected_failed_count'] == 1
    assert args._trace_meta['source_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert requests[1]['submitted_output_tokens'] == 200  # no implicit 128 cap


def test_burstgpt_relative_day_and_labels(tmp_path):
    path = trace_file(tmp_path, [[100, 20, 30, 'GPT-4', 'a', 'API log'],
                                [86400.5, 200, 300, 'ChatGPT', 'session', 'Conversation log'],
                                [172801, 30, 40, 'GPT-4', 'b', 'API log']], burst=True)
    args = arguments(path, '--day', '1', '--require-full-window')
    nhpp.plan(args)
    row = args._requests[0]
    assert row['planned_s'] == .5
    assert row['source_model'] == 'ChatGPT'
    assert row['source_session_id'] == 'session'
    assert row['source_log_type'] == 'Conversation log'
    assert row['source_row'] == 2
    assert args._trace_meta['trace_format'] == 'burstgpt'
    assert args._trace_meta['observations_span_window'] is True
    assert args._trace_meta['window_start'] == 'relative_seconds:86400'


def test_azure_timezone_offset_and_fraction():
    parsed = traces.parse_timestamp('2024-05-10T01:00:00.1234567+01:00')
    assert parsed.isoformat() == '2024-05-10T00:00:00.123456+00:00'


def test_full_window_preflight_rejects_partial_day(tmp_path):
    path = trace_file(tmp_path, [['2024-05-10 18:00:00', 20, 30], ['2024-05-10 19:00:00', 20, 30]])
    assert nhpp.main(['--trace', str(path), '--require-full-window', '--dry-run']) == 2
    rows, meta = traces.read_trace(path)
    assert len(rows) == 2 and meta['observations_span_window'] is False


@pytest.mark.parametrize('bad', [float('nan'), -1, 1.5, 'oops'])
def test_malformed_token_row_reports_filename_and_line(tmp_path, bad):
    path = trace_file(tmp_path, [['2024-05-10 00:00:00', bad, 20]])
    with pytest.raises(ValueError, match=r'input.csv: CSV line 2:'):
        traces.read_trace(path)


def test_empty_bad_headers_and_missing_day(tmp_path):
    path = tmp_path / 'empty.csv'
    path.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\n')
    with pytest.raises(ValueError, match='no data rows'):
        traces.read_trace(path)
    path.write_text('timestamp,whatever\n1,2\n')
    with pytest.raises(ValueError, match='columns'):
        traces.read_trace(path)
    path = trace_file(tmp_path, [['2024-05-10 18:00:00', 20, 30]])
    with pytest.raises(ValueError, match='no successful requests on day 1'):
        traces.read_trace(path, day=1)


def test_seeded_scaling_preserves_pairs_and_compression():
    rows = [dict(source_row=i, offset_s=float(i), prompt_tokens=i+1, output_tokens=i+2) for i in range(100)]
    selected = traces.replay_requests(rows, .5, 4, 10)
    assert selected == traces.replay_requests(rows, .5, 4, 10)
    assert 30 < len(selected) < 70
    assert all(r['planned_s'] == r['source_row'] / 4 for r in selected)
    assert all(r['output_tokens'] == r['prompt_tokens'] + 1 for r in selected)
    copied = traces.replay_requests(rows, 2.5, 1, 10)
    for source in rows:
        assert sum(r['source_row'] == source['source_row'] for r in copied) in (2, 3)
    assert [r['source_row'] for r in traces.replay_requests(rows, 1, 1, 99)] == list(range(100))


def test_clipping_never_increases_targets_or_exceeds_budget():
    assert traces.clip_tokens(100, 200, 4096) == (100, 200, [])
    assert traces.clip_tokens(6000, 2000, 4096) == (3072, 1024, ['context_budget'])
    assert traces.clip_tokens(100, 200, 4096, 128) == (100, 128, ['explicit_output_cap'])
    for prompt in (1, 2, 50, 4096, 99999):
        for output in (1, 2, 128, 99999):
            for cap in (None, 1, 128):
                p, o, _ = traces.clip_tokens(prompt, output, 4096, cap)
                assert 1 <= p <= prompt and 1 <= o <= min(output, cap or output) and p+o <= 4096


def test_offline_dry_run_describes_coverage_clipping_and_distributions(tmp_path, capsys, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 18:00:00', 6000, 2000]])
    monkeypatch.setattr(nhpp, 'post_json', lambda *a: pytest.fail('dry-run contacted server'))
    assert nhpp.main(['--trace', str(path), '--dry-run']) == 0
    out = capsys.readouterr().out
    assert 'clipped requests: 1' in out
    assert 'not confirmed idle' in out and 'peak requests/minute: 1' in out
    assert 'hour 18:' in out and 'observed span:' in out
    assert 'original_prompt_tokens' in out


def test_trace_poisson_is_explicit_and_sinusoid_defaults_unchanged(tmp_path):
    path = trace_file(tmp_path, [['2024-05-10 00:00:05', 20, 30], ['2024-05-10 00:00:06', 50, 60]])
    args = arguments(path, '--trace-mode', 'poisson', '--hours', '0.1', '--rate-scale', '100')
    nhpp.plan(args)
    assert args._requests and args._trace_meta['trace_mode'] == 'poisson'
    assert all((r['prompt_tokens'], r['output_tokens']) in [(20, 30), (50, 60)] for r in args._requests)
    args = arguments(None, '--hours', '.01', '--base-rate', '1', '--peak-rate', '1')
    nhpp.plan(args)
    assert args._requests and all(r['submitted_output_tokens'] == 128 for r in args._requests)


@pytest.mark.parametrize('flag,value', [('--compress', '0'), ('--hours', 'nan'), ('--rate-scale', '-1'),
                                       ('--context-tokens', '1'), ('--max-inflight', '0'), ('--day', '-1')])
def test_bad_cli_values_fail_without_server(flag, value):
    assert nhpp.main([flag, value, '--dry-run']) == 2


def test_tokenize_pool_errors_are_actionable(monkeypatch):
    args = arguments()
    monkeypatch.setattr(nhpp, 'post_json', lambda *a: {'tokens': []})
    with pytest.raises(ValueError, match='/tokenize'):
        nhpp.tokenize_pool(args)


def test_request_payload_and_queue_logging(tmp_path, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 00:00:05', 3, 9]])
    args = arguments(path)
    nhpp.plan(args)
    calls = []
    def post(url, payload, timeout):
        calls.append((url, payload))
        return dict(choices=[{'text': 'ok'}], usage=dict(prompt_tokens=3, completion_tokens=9))
    monkeypatch.setattr(nhpp, 'post_json', post)
    async def exercise():
        sem = asyncio.Semaphore(0)
        log, stats, clock = io.StringIO(), {'ok': 0, 'err': 0}, SimpleNamespace(now=5.)
        task = asyncio.create_task(nhpp.fire(0, args._requests[0], 0, args, [100, 200, 300], sem, log, stats,
                                            clock=lambda: clock.now))
        await asyncio.sleep(0)
        assert not calls
        clock.now = 8
        sem.release()
        await task
        return json.loads(log.getvalue()), stats
    rec, stats = asyncio.run(exercise())
    assert calls[0][0].endswith('/v1/completions')
    assert len(calls[0][1]['prompt']) == 3 and all(isinstance(t, int) for t in calls[0][1]['prompt'])
    assert calls[0][1]['max_tokens'] == 9 and calls[0][1]['ignore_eos'] is True
    assert rec['queued_s'] == 3 and rec['sent_s'] == 8 and rec['source_row'] == 1
    assert rec['status'] == 'ok' and stats['ok'] == 1


def test_request_server_failure_is_logged_and_counted(tmp_path, monkeypatch):
    args = arguments()
    nhpp.plan(args)
    def fail(*a):
        raise OSError('server down')
    monkeypatch.setattr(nhpp, 'post_json', fail)
    async def exercise():
        log, stats = io.StringIO(), {'ok': 0, 'err': 0}
        await nhpp.fire(0, dict(planned_s=0, prompt_tokens=1, output_tokens=1, submitted_prompt_tokens=1, submitted_output_tokens=1),
                        0, args, None, asyncio.Semaphore(1), log, stats, clock=lambda: 1.)
        return json.loads(log.getvalue()), stats
    rec, stats = asyncio.run(exercise())
    assert rec['status'] == 'error' and 'server down' in rec['error'] and stats['err'] == 1


def test_mocked_clock_preserves_quiet_window_and_drains(tmp_path, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 00:00:10', 20, 30]])
    args = arguments(path, '--hours', '1', '--log', str(tmp_path / 'request.jsonl'))
    lam, tokens, arrivals = nhpp.plan(args)
    monkeypatch.setattr(nhpp, 'tokenize_pool', lambda a: [1, 2, 3])
    clock = SimpleNamespace(now=0.)
    sleeps, events = [], []
    async def sleep(delay):
        sleeps.append(delay)
        clock.now += delay
        await asyncio.sleep(0)
    async def fire(*a, **kw):
        events.append('started')
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        events.append('finished')
    monkeypatch.setattr(nhpp, 'fire', fire)
    assert asyncio.run(nhpp.run(args, lam, tokens, arrivals, clock=lambda: clock.now, sleep=sleep)) == 0
    assert sleeps == [10., 3590.]
    assert events == ['started', 'finished']
    lines = [json.loads(s) for s in args.log.read_text().splitlines()]
    assert lines[-1]['summary']['elapsed_s'] == 3600
    assert lines[0]['header']['trace']['planned_request_count'] == 1


def test_no_requests_after_sampling_still_holds_window(tmp_path, monkeypatch):
    args = arguments(None, '--hours', '1', '--base-rate', '0', '--peak-rate', '0', '--log', str(tmp_path/'empty.jsonl'))
    lam, tokens, arrivals = nhpp.plan(args)
    clock = SimpleNamespace(now=0.)
    async def sleep(delay):
        clock.now += delay
    assert asyncio.run(nhpp.run(args, lam, tokens, arrivals, clock=lambda: clock.now, sleep=sleep)) == 0
    assert clock.now == 3600


def test_meta_contains_reproducibility_and_clipping(tmp_path, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 00:00:05', 6000, 2000]])
    args = arguments(path)
    nhpp.plan(args)
    monkeypatch.setenv('PAI_RUN_DIR', str(tmp_path/'run'))
    result = nhpp.write_workload_meta(args, len(args._requests), tmp_path/'requests.jsonl')
    meta = json.loads(result.read_text())
    assert meta['trace']['source_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta['context_tokens'] == 4096 and meta['max_tokens'] is None
    assert meta['summary']['clipped_requests'] == 1 and meta['trace_mode'] == 'replay'


def test_last_request_is_drained_after_observation_window(tmp_path, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 00:00:09', 20, 30]])
    args = arguments(path, '--hours', str(10/3600), '--log', str(tmp_path/'drain.jsonl'))
    lam, tokens, arrivals = nhpp.plan(args)
    monkeypatch.setattr(nhpp, 'tokenize_pool', lambda a: [1, 2, 3])
    clock = SimpleNamespace(now=0.)
    events = []
    async def exercise():
        reached_end = asyncio.Event()
        async def sleep(delay):
            clock.now += delay
            if clock.now >= 10:
                reached_end.set()
            await asyncio.sleep(0)
        async def fire(*a, **kw):
            events.append('started')
            await reached_end.wait()
            await asyncio.sleep(0)
            clock.now += 2
            events.append('drained')
        monkeypatch.setattr(nhpp, 'fire', fire)
        return await nhpp.run(args, lam, tokens, arrivals, clock=lambda: clock.now, sleep=sleep)
    assert asyncio.run(exercise()) == 0
    assert events == ['started', 'drained'] and clock.now == pytest.approx(12)
    assert json.loads(args.log.read_text().splitlines()[-1])['summary']['elapsed_s'] == pytest.approx(12)


def test_failed_zero_input_row_is_counted_and_excluded(tmp_path):
    path = trace_file(tmp_path, [['2024-05-10 00:00:00', 0, 0], ['2024-05-10 01:00:00', 20, 30]])
    rows, meta = traces.read_trace(path)
    assert len(rows) == 1 and meta['source_failed_count'] == 1


def test_trace_poisson_scale_one_still_labeled_resampled(tmp_path):
    path = trace_file(tmp_path, [['2024-05-10 00:00:00', 20, 30]])
    args = arguments(path, '--trace-mode', 'poisson')
    nhpp.plan(args)
    assert args._trace_meta['scaling'] == 'poisson_resampled'


def test_tokenizer_rejects_bool_ids_and_reports_connection_failure(monkeypatch):
    args = arguments()
    monkeypatch.setattr(nhpp, 'post_json', lambda *a: {'tokens': [True]})
    with pytest.raises(ValueError, match='integer token IDs'):
        nhpp.tokenize_pool(args)
    def failed(*a):
        raise OSError('connection refused')
    monkeypatch.setattr(nhpp, 'post_json', failed)
    with pytest.raises(ValueError, match='connection refused'):
        nhpp.tokenize_pool(args)


@pytest.mark.parametrize('server_fails', [False, True])
def test_short_trace_run_end_to_end_with_mock_http(tmp_path, monkeypatch, server_fails):
    path = trace_file(tmp_path, [['2024-05-10 00:00:00.001', 6000, 2000]])
    calls = []
    def post(url, payload, timeout):
        calls.append((url, payload))
        if url.endswith('/tokenize'):
            return {'tokens': [100, 200, 300, 400]}
        if server_fails:
            raise OSError('test server offline')
        return {'choices': [{'text': 'ok'}], 'usage': {'prompt_tokens': len(payload['prompt']),
                                                     'completion_tokens': payload['max_tokens']}}
    monkeypatch.setattr(nhpp, 'post_json', post)
    monkeypatch.setenv('PAI_RUN_DIR', str(tmp_path/'measurement'))
    log = tmp_path/'http.jsonl'
    rc = nhpp.main(['--trace', str(path), '--hours', str(.02/3600), '--model', 'qwen', '--log', str(log)])
    assert rc == (2 if server_fails else 0)
    assert len(calls) == 2 and calls[0][0].endswith('/tokenize')
    payload = calls[1][1]
    assert len(payload['prompt']) == 3072 and payload['max_tokens'] == 1024
    assert payload['add_special_tokens'] is False
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    request = rows[1]
    assert request['prompt_tokens'] == (6000 if server_fails else 3072)
    assert request['output_tokens'] == 2000
    assert request['original_prompt_tokens'] == 6000 and request['original_output_tokens'] == 2000
    assert request['clipping_reasons'] == ['context_budget']
    assert rows[-1]['summary']['elapsed_s'] >= .02
    assert rows[-1]['summary']['err'] == int(server_fails)
    meta = json.loads((tmp_path/'measurement/workload/meta.json').read_text())
    assert meta['trace']['source_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_router_least_loaded_and_round_robin():
    router = nhpp.Router(3)
    assert [router.pick(i) for i in range(3)] == [0, 1, 2]
    router.done(1)
    assert router.pick(3) == 1
    rr = nhpp.Router(3, 'round-robin')
    assert [rr.pick(i) for i in range(5)] == [0, 1, 2, 0, 1]


def test_several_urls_spread_requests_and_record_the_server(tmp_path, monkeypatch):
    path = trace_file(tmp_path, [['2024-05-10 00:00:00.001', 20, 10], ['2024-05-10 00:00:00.002', 20, 10],
                                 ['2024-05-10 00:00:00.003', 20, 10], ['2024-05-10 00:00:00.004', 20, 10]])
    calls = []
    def post(url, payload, timeout):
        calls.append(url)
        if url.endswith('/tokenize'):
            return {'tokens': [1, 2, 3]}
        return {'choices': [{'text': 'ok'}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10}}
    monkeypatch.setattr(nhpp, 'post_json', post)
    monkeypatch.setenv('PAI_RUN_DIR', str(tmp_path / 'measurement'))
    log = tmp_path / 'multi.jsonl'
    rc = nhpp.main(['--trace', str(path), '--hours', str(.02 / 3600), '--model', 'qwen', '--log', str(log),
                    '--url', 'http://a:8001/v1', '--url', 'http://b:8002/v1', '--routing', 'round-robin'])
    assert rc == 0
    assert calls[0] == 'http://a:8001/tokenize'
    rows = [json.loads(s) for s in log.read_text().splitlines()][1:-1]
    assert [r['server'] for r in rows] == [0, 1, 0, 1]
    assert {r['server_url'] for r in rows} == {'http://a:8001/v1', 'http://b:8002/v1'}
    summary = json.loads(log.read_text().splitlines()[-1])['summary']
    assert [s['ok'] for s in summary['per_server']] == [2, 2]
    meta = json.loads((tmp_path / 'measurement/workload/meta.json').read_text())
    assert meta['n_servers'] == 2 and meta['max_inflight_total'] == 2 * meta['max_inflight_per_server']
    assert meta['server_urls'] == ['http://a:8001/v1', 'http://b:8002/v1']


def test_single_url_still_default():
    args = arguments()
    assert nhpp.server_urls(args) == ['http://127.0.0.1:8001/v1']
