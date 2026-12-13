#!/usr/bin/env python3
"""Measure inference with a sinusoidal NHPP or recorded production arrivals.

Trace replay preserves recorded offsets and each request's token-length pair.
Content is synthetic; original model semantics, sessions, and cache reuse are
not reproduced. Use --trace-mode poisson to resample per-minute trace rates.
--dry-run validates and describes a plan without contacting a server.

Several --url flags spread the requests over several servers (one per GPU),
each with its own --max-inflight cap. Every request records the server that
served it, so it can be matched to that GPU's power trace. --routing
least-loaded (default) sends each arrival to the server with the fewest
unfinished requests; round-robin sends request i to server i mod N, the same
assignment on every rerun.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Also support: python pai_workloads/nhpp_load.py ...
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pai_workloads.traces import (
    clip_tokens, describe_requests, rate_profile, read_trace, replay_requests,
)

WORDS = ("data center power model energy request token batch latency server cache "
         "memory kernel thermal cooling rack load queue sample voltage current shunt "
         "network gradient tensor matrix vector schedule arrival process poisson").split()


# --------------------------------------------------------------------------- rate profiles

def sinusoid_profile(base: float, peak: float, peak_hour: float):
    """lambda(t) in requests/s, t in seconds of experiment time; a 24 h cosine."""
    def lam(t: float) -> float:
        h = (t / 3600.0) % 24.0
        return base + (peak - base) * (1.0 + math.cos(2 * math.pi * (h - peak_hour) / 24.0)) / 2.0
    return lam


def load_trace(path: Path, day: int, rate_scale: float, bin_sec: int = 60):
    """Compatibility helper for callers that need the old daily rate profile."""
    rows, meta = read_trace(path, day=day)
    return (rate_profile(rows, 24, rate_scale, bin_sec),
            [(r['prompt_tokens'], r['output_tokens']) for r in rows],
            meta['window_start'][:10], len(rows))


# --------------------------------------------------------------------------- arrivals

def thinning(lam, horizon_s: float, rng: random.Random, grid_s: float = 60.0) -> list[float]:
    """Lewis-Shedler thinning: arrival times (experiment seconds) on [0, horizon)."""
    lam_max = max(lam(t) for t in frange(0.0, horizon_s, grid_s)) * 1.001
    if lam_max <= 0:
        return []
    out, t = [], 0.0
    while True:
        t += rng.expovariate(lam_max)
        if t >= horizon_s:
            return out
        if rng.random() * lam_max <= lam(t):
            out.append(t)


def frange(a: float, b: float, step: float):
    x = a
    while x < b:
        yield x
        x += step


# --------------------------------------------------------------------------- requests

def make_prompt(n_tokens: int, rng: random.Random) -> str:
    # Approximate token lengths for the legacy sinusoidal text prompts.
    return " ".join(rng.choice(WORDS) for _ in range(max(1, int(n_tokens / 1.3))))


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def tokenize_pool(args):
    """Get real model token IDs once, outside the timed request window."""
    root = args.url.rstrip('/')
    if root.endswith('/v1'):
        root = root[:-3]
    text = make_prompt(4096, random.Random(args.seed))
    try:
        result = post_json(root + '/tokenize', {
            'model': args.model, 'prompt': text, 'add_special_tokens': False,
        }, args.timeout)
        tokens = result['tokens']
        if not tokens or not isinstance(tokens, list) or not all(type(t) is int and t >= 0 for t in tokens):
            raise ValueError('response must contain a nonempty list of integer token IDs')
        return tokens
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'Trace replay requires the server /tokenize endpoint: {exc}') from exc


def server_urls(args) -> list[str]:
    """Every server the requests go to (one --url, or several)."""
    return list(getattr(args, 'urls', None) or [args.url])


class _UrlAction(argparse.Action):
    """--url may repeat; ``args.url`` stays the first one (tokenize, old callers)."""
    def __call__(self, parser, namespace, values, option_string=None):
        urls = list(getattr(namespace, 'urls', None) or [])
        urls.append(values)
        namespace.urls = urls
        namespace.url = urls[0]


class Router:
    """Chooses the server for each arrival and tracks unfinished requests."""
    def __init__(self, n: int, mode: str = 'least-loaded'):
        self.n, self.mode = n, mode
        self.load = [0] * n
        self.next = 0

    def pick(self, i: int) -> int:
        if self.mode == 'round-robin' or self.n == 1:
            choice = i % self.n
        else:
            # Fewest unfinished requests; ties rotate so idle servers share evenly.
            low = min(self.load)
            tied = [k for k in range(self.n) if self.load[k] == low]
            choice = min(tied, key=lambda k: (k - self.next) % self.n)
            self.next = (choice + 1) % self.n
        self.load[choice] += 1
        return choice

    def done(self, k: int) -> None:
        self.load[k] -= 1


async def fire(i, request, start_mono, args, token_pool, sem, log, stats, clock=None, server=0, router=None):
    monotonic = clock or time.monotonic
    url = server_urls(args)[server]
    planned = request['planned_s']
    p_tok, o_tok = request['submitted_prompt_tokens'], request['submitted_output_tokens']
    # Per-request seeds make content independent of concurrent task ordering.
    rng = random.Random(args.seed + 1 + i)
    payload = {'model': args.model, 'max_tokens': o_tok, 'ignore_eos': True, 'stream': False}
    if args.trace:
        payload['prompt'] = [rng.choice(token_pool) for _ in range(p_tok)]
        payload['add_special_tokens'] = False
        endpoint = '/completions'
    else:
        payload['messages'] = [{'role': 'user', 'content': make_prompt(p_tok, rng)}]
        endpoint = '/chat/completions'
    rec = dict(request, id=i, prompt_tokens_req=p_tok, max_tokens=o_tok,
               original_prompt_tokens=request['prompt_tokens'],
               original_output_tokens=request['output_tokens'],
               content='synthetic', timestamp_fidelity=args.trace_mode if args.trace else 'poisson',
               server=server, server_url=url)
    async with sem:
        t_send = monotonic()
        rec['queued_s'] = max(0.0, t_send - (start_mono + planned))
        rec['sent_s'] = t_send - start_mono
        rec['sent'] = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            data = await asyncio.to_thread(post_json, url.rstrip('/') + endpoint, payload, args.timeout)
            if not isinstance(data, dict) or data.get('error') or not data.get('choices'):
                raise ValueError(f'invalid completion response: {str(data)[:160]}')
            usage = data.get('usage', {})
            rec.update(status='ok', prompt_tokens=usage.get('prompt_tokens'),
                       completion_tokens=usage.get('completion_tokens'))
            stats['ok'] += 1
            if 'per_server' in stats:
                stats['per_server'][server]['ok'] += 1
        except (OSError, ValueError, TypeError) as exc:
            rec.update(status='error', error=str(exc)[:300])
            stats['err'] += 1
            if 'per_server' in stats:
                stats['per_server'][server]['err'] += 1
        finally:
            if router is not None:
                router.done(server)
        t_done = monotonic()
        rec['done_s'] = t_done - start_mono
        rec['done'] = dt.datetime.now(dt.timezone.utc).isoformat()
        rec['latency_s'] = t_done - t_send
    log.write(json.dumps(rec) + '\n')
    log.flush()


async def run(args, lam, tokens, arrivals: list[float], *, clock=None, sleep=None) -> int:
    monotonic = clock or time.monotonic
    wait = sleep or asyncio.sleep
    token_pool = await asyncio.to_thread(tokenize_pool, args) if args.trace else None
    urls = server_urls(args)
    sems = [asyncio.Semaphore(args.max_inflight) for _ in urls]
    router = Router(len(urls), getattr(args, 'routing', 'least-loaded'))
    stats = {'ok': 0, 'err': 0}
    if len(urls) > 1:
        stats['per_server'] = [{'url': u, 'ok': 0, 'err': 0} for u in urls]
    log_path = args.log or default_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_workload_meta(args, len(arrivals), log_path)
    if os.environ.get("PAI_RESEARCH_ASSETS") and os.environ.get("PAI_RUN_DIR"):
        import shutil
        root = Path(os.environ["PAI_RESEARCH_ASSETS"])
        destination = Path(os.environ["PAI_RUN_DIR"]) / "workload"
        for name in ("assets.lock.json", "calibration.json"):
            shutil.copyfile(root / name, destination / name)
    duration = args.hours * 3600 / args.compress
    requests = args._requests
    with open(log_path, 'w') as log:
        header = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith('_')},
                  'n_arrivals': len(requests), 'started': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'trace': getattr(args, '_trace_meta', None), 'summary': args._summary,
                  'rate_per_min': [lam(t * 60) for t in range(math.ceil(args.hours * 60))]}
        log.write(json.dumps({'header': header}) + '\n')
        log.flush()
        print(f"[nhpp] {len(requests)} requests; hold {duration:g} s, then drain; log: {log_path}", flush=True)
        start_mono = monotonic()
        # Retain only pending tasks, rather than all completed responses over a day.
        pending = set()
        task_errors = []
        def finished(task):
            pending.discard(task)
            if not task.cancelled() and task.exception() is not None:
                task_errors.append(task.exception())
        try:
            for i, request in enumerate(requests):
                delay = start_mono + request['planned_s'] - monotonic()
                if delay > 0:
                    await wait(delay)
                if task_errors:
                    raise task_errors[0]
                k = router.pick(i)
                if len(urls) > 1:
                    task = asyncio.create_task(fire(i, request, start_mono, args, token_pool, sems[k], log, stats,
                                                    clock=monotonic, server=k, router=router))
                else:
                    task = asyncio.create_task(fire(i, request, start_mono, args, token_pool, sems[0], log, stats,
                                                    clock=monotonic))
                pending.add(task)
                task.add_done_callback(finished)
                # Yield even for simultaneous requests so finished work can be reaped.
                await asyncio.sleep(0)
            remaining = start_mono + duration - monotonic()
            if remaining > 0:
                await wait(remaining)
            if pending:
                await asyncio.gather(*list(pending))
            if task_errors:
                raise task_errors[0]
        finally:
            for task in list(pending):
                task.cancel()
            if pending:
                await asyncio.gather(*list(pending), return_exceptions=True)
        log.write(json.dumps({'summary': dict(stats, finished=dt.datetime.now(dt.timezone.utc).isoformat(),
                                             elapsed_s=monotonic() - start_mono)}) + '\n')
    print(f"[nhpp] done: {stats['ok']} ok, {stats['err']} errors; log: {log_path}")
    for k, row in enumerate(stats.get('per_server', [])):
        print(f"[nhpp]   server {k} ({row['url']}): {row['ok']} ok, {row['err']} errors")
    return 0 if stats['err'] == 0 else 2


def default_log_path() -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.environ.get("PAI_RUN_DIR")
    base = Path(run_dir) / "workload" if run_dir else Path.cwd()
    return base / f"nhpp_requests_{stamp}.jsonl"


def write_workload_meta(args, n_arrivals: int, log_path: Path) -> Path | None:
    """<run>/workload/meta.json: how this run should be indexed in the dataset.

    `pai` folds this into the run manifest at finalize. Keys are the shared
    vocabulary (workload, model, profile, ...); add fields, never rename them.
    """
    run_dir = os.environ.get("PAI_RUN_DIR")
    if not run_dir:
        return None
    meta = {
        "workload": "nhpp-load",
        "gpu_assignment": json.loads(os.environ.get("PAI_GPU_ASSIGNMENT", "null")),
        "experiment_fingerprint": os.environ.get("PAI_RESEARCH_FINGERPRINT"),
        "purpose": os.environ.get("PAI_RESEARCH_PURPOSE"),
        "workload_version": "0.2.0",
        "type": "inference",
        "model": args.model,
        "server_url": args.url,
        "server_urls": server_urls(args),
        "n_servers": len(server_urls(args)),
        "routing": getattr(args, "routing", "least-loaded") if len(server_urls(args)) > 1 else None,
        "max_inflight_per_server": args.max_inflight,
        "max_inflight_total": args.max_inflight * len(server_urls(args)),
        "server_layout": json.loads(os.environ.get("PAI_SERVER_LAYOUT", "null")),
        "profile": f"trace:{args.trace.name}" if args.trace else "sinusoid",
        "trace_day": args.day if args.trace else None,
        "rate_scale": args.rate_scale if args.trace else None,
        "base_rate_rps": None if args.trace else args.base_rate,
        "peak_rate_rps": None if args.trace else args.peak_rate,
        "peak_hour": None if args.trace else args.peak_hour,
        "experiment_hours": args.hours,
        "compress": args.compress,
        "wall_hours": args.hours / args.compress,
        "prompt_tokens": None if args.trace else args.prompt_tokens,
        "max_tokens": args.max_tokens if args.trace else (args.max_tokens or 128),
        "context_tokens": args.context_tokens if args.trace else None,
        "trace_mode": args.trace_mode if args.trace else None,
        "trace": getattr(args, "_trace_meta", None),
        "summary": getattr(args, "_summary", None),
        "content": "synthetic; original semantics, sessions and cache reuse are not reproduced",
        "max_inflight": args.max_inflight,
        "seed": args.seed,
        "n_requests_planned": n_arrivals,
        "request_log": log_path.name,
        "run_id": os.environ.get("PAI_RUN_ID"),
    }
    path = Path(run_dir) / "workload" / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True))
    return path


# --------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8001/v1", action=_UrlAction,
                   help="OpenAI-compatible base URL; repeat for several servers (one per GPU)")
    p.add_argument("--routing", choices=["least-loaded", "round-robin"], default="least-loaded",
                   help="with several --url: which server gets each request")
    p.add_argument("--model", default="default", help="model name as the server reports it")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--profile", choices=["sinusoid"], default="sinusoid")
    src.add_argument("--trace", type=Path, help="Azure or BurstGPT CSV")
    p.add_argument("--trace-format", choices=["auto", "azure", "burstgpt"], default="auto")
    p.add_argument("--trace-mode", choices=["replay", "poisson"], default="replay",
                   help="recorded arrival times, or Poisson resampling from minute rates")
    p.add_argument("--context-tokens", type=int, default=4096,
                   help="trace input + output token budget; must match the server")
    p.add_argument("--require-full-window", action="store_true",
                   help="fail unless the observed trace span brackets the requested window")
    p.add_argument("--busiest-window", action="store_true", help="Select the busiest whole-hour window within the chosen day")
    p.add_argument("--plan-cache", type=Path, help="Reuse a checksummed replay plan prepared by an offline dry run")
    p.add_argument("--day", type=int, default=0, help="which day of the trace to replay (0 = first)")
    p.add_argument("--rate-scale", type=float, default=1.0, help="multiply the trace's rate (before --compress)")
    p.add_argument("--hours", type=float, default=24.0, help="experiment-time length")
    p.add_argument("--compress", type=float, default=1.0, help="time compression: 24 means a day runs in 1 h")
    p.add_argument("--base-rate", type=float, default=0.05, help="sinusoid: night rate, requests/s")
    p.add_argument("--peak-rate", type=float, default=0.5, help="sinusoid: peak rate, requests/s")
    p.add_argument("--peak-hour", type=float, default=14.0, help="sinusoid: hour of the peak")
    p.add_argument("--prompt-tokens", type=int, default=256, help="prompt length when no trace")
    p.add_argument("--max-tokens", type=int, help="output length (sinusoid default: 128); optional explicit trace output cap")
    p.add_argument("--max-inflight", type=int, default=64, help="client-side concurrency cap, per server")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", type=Path, help="JSONL request log (default: $PAI_RUN_DIR/workload/...)")
    p.add_argument("--dry-run", action="store_true", help="print planned arrivals per hour and exit")
    return p


def validate_args(args):
    for name in ('hours', 'compress', 'rate_scale', 'timeout'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
    if args.day < 0 or args.max_inflight < 1 or args.prompt_tokens < 1 or args.context_tokens < 2:
        raise ValueError('day must be nonnegative, token/concurrency limits positive, and context at least 2')
    if args.max_tokens is not None and args.max_tokens < 1:
        raise ValueError('--max-tokens must be positive')
    if not (math.isfinite(args.base_rate) and math.isfinite(args.peak_rate) and
            0 <= args.base_rate <= args.peak_rate and math.isfinite(args.peak_hour)):
        raise ValueError('sinusoidal rates must be finite and satisfy 0 <= base <= peak')
    if (args.busiest_window or args.plan_cache) and not args.trace:
        raise ValueError("--busiest-window and --plan-cache require --trace")
    if args.require_full_window and not args.trace:
        raise ValueError('--require-full-window needs --trace')


def plan(args):
    validate_args(args)
    rng = random.Random(args.seed)
    tokens = None
    if args.trace:
        from .research_assets import digest, write_json
        signature = {k: str(getattr(args, k)) for k in ('trace','day','hours','trace_format','require_full_window',
                     'busiest_window','trace_mode','rate_scale','compress','seed','context_tokens','max_tokens')}
        if args.plan_cache and args.plan_cache.exists():
            cached = json.loads(args.plan_cache.read_text())
            if cached['signature'] != signature or cached['trace']['source_sha256'] != digest(args.trace):
                raise ValueError('Replay plan cache no longer matches source/options; remove it and repeat offline preflight')
            args._requests = cached['requests']; args._summary = cached['summary']; args._trace_meta = cached['trace']
            print(f"[nhpp] using verified replay plan {args.plan_cache}")
            rates = cached['rates_rps_per_minute']
            def cached_rate(t):
                return rates[min(int(t // 60), len(rates)-1)] if 0 <= t < args.hours*3600 else 0.0
            return cached_rate, None, [r['planned_s'] for r in args._requests]
        rows, meta = read_trace(args.trace, args.day, args.hours, args.trace_format, args.require_full_window, args.busiest_window)
        lam_exp = rate_profile(rows, args.hours, args.rate_scale)
        tokens = [(r['prompt_tokens'], r['output_tokens']) for r in rows]
        if args.trace_mode == 'replay':
            requests = replay_requests(rows, args.rate_scale, args.compress, args.seed)
        else:
            arrivals = thinning(lambda t: args.compress * lam_exp(t * args.compress),
                                args.hours * 3600 / args.compress, rng, 60 / args.compress)
            token_rng = random.Random(args.seed + 1)
            requests = [dict(token_rng.choice(rows), planned_s=t, replica=0) for t in arrivals]
        for row in requests:
            p, o, reasons = clip_tokens(row['prompt_tokens'], row['output_tokens'], args.context_tokens, args.max_tokens)
            row.update(submitted_prompt_tokens=p, submitted_output_tokens=o, clipping_reasons=reasons)
        meta.update(trace_mode=args.trace_mode, rate_scale=args.rate_scale, compress=args.compress,
                    planned_request_count=len(requests), content='synthetic',
                    scaling='poisson_resampled' if args.trace_mode == 'poisson' else
                    ('unchanged' if args.rate_scale == 1 else 'sampled' if args.rate_scale < 1 else 'replicated'))
        args._trace_meta = meta
        print(f"[nhpp] {meta['trace_format']} trace: day {args.day}, {len(rows)} successful source requests; {args.trace_mode}")
    else:
        lam_exp = sinusoid_profile(args.base_rate, args.peak_rate, args.peak_hour)
        arrivals = thinning(lambda t: args.compress * lam_exp(t * args.compress),
                            args.hours * 3600 / args.compress, rng, 60 / args.compress)
        requests = [dict(planned_s=t, prompt_tokens=args.prompt_tokens, output_tokens=args.max_tokens or 128,
                         submitted_prompt_tokens=args.prompt_tokens, submitted_output_tokens=args.max_tokens or 128,
                         clipping_reasons=[]) for t in arrivals]
    args._requests = requests
    args._summary = describe_requests(requests, args.hours, args.compress)
    if args.trace and args.plan_cache:
        write_json(args.plan_cache, {'signature':signature,'trace':args._trace_meta,'requests':requests,'summary':args._summary,
                                     'rates_rps_per_minute':[lam_exp(t*60) for t in range(math.ceil(args.hours*60))]})
    return lam_exp, tokens, [r['planned_s'] for r in requests]


def print_plan(args):
    summary = args._summary
    print(f"[nhpp] {len(args._requests)} arrivals over {args.hours} h experiment time "
          f"({args.hours / args.compress:.2f} h wall at x{args.compress})")
    if args.trace:
        meta = args._trace_meta
        print(f"[nhpp] observed span: {meta['observed_start']} .. {meta['observed_end']} ({meta['timestamp_basis']})")
        print(f"[nhpp] selected window: {meta['window_start']} .. {meta['window_end']}")
        print(f"[nhpp] source rows {meta['source_request_count']}; selected successful {meta['selected_source_count']}; "
              f"excluded zero-output rows {meta['source_failed_count']} total, {meta['selected_failed_count']} selected")
        print(f"[nhpp] observed span brackets window: {meta['observations_span_window']}; "
              'gaps contain no observations, not confirmed idle')
        print(f"[nhpp] rate scale {args.rate_scale:g}; {meta['scaling']}; sha256 {meta['source_sha256']}")
        print('[nhpp] synthetic content; original model semantics, sessions and cache reuse are not reproduced')
    peak = summary['peak_requests_per_minute']
    print(f"[nhpp] peak requests/minute: {peak} experiment time; {summary['peak_wall_requests_per_minute']} wall time")
    for key in ('original_prompt_tokens', 'original_output_tokens', 'submitted_prompt_tokens', 'submitted_output_tokens'):
        print(f"[nhpp] {key}: {summary[key]}")
    print(f"[nhpp] clipped requests: {summary['clipped_requests']}; reasons: {summary['clipping_reasons']}")
    counts = summary['hourly_counts']
    for hour, count in enumerate(counts):
        print(f"  hour {hour:2d}: {count:6d}  {'#' * (60 * count // max(1, max(counts)))}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        lam_exp, tokens, arrivals = plan(args)
        if args.dry_run:
            print_plan(args)
            return 0
        return asyncio.run(run(args, lam_exp, tokens, arrivals))
    except (OSError, ValueError) as exc:
        print(f'[nhpp] error: {exc}', file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
