"""Read production trace metadata without inventing activity in unobserved gaps."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import math
import random
import re
from pathlib import Path


def parse_timestamp(value: str) -> dt.datetime:
    value = re.sub(r'(\.\d{6})\d+', r'\1', value.strip()).replace('Z', '+00:00')
    parsed = dt.datetime.fromisoformat(value)
    return parsed.astimezone(dt.timezone.utc) if parsed.tzinfo else parsed


def _number(value, field, *, integer=False):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (integer and not number.is_integer()):
        raise ValueError(f'{field} must be a finite nonnegative ' + ('integer' if integer else 'number'))
    return int(number) if integer else number


def _columns(fieldnames, trace_format):
    columns = {re.sub(r'[^a-z0-9]', '', name.lower()): name for name in fieldnames or [] if name}
    fmt = trace_format
    if fmt == 'auto':
        fmt = 'burstgpt' if 'requesttokens' in columns and 'responsetokens' in columns else 'azure'
    aliases = (('requesttokens',), ('responsetokens',)) if fmt == 'burstgpt' else (
        ('contexttokens', 'prompttokens', 'inputtokens'), ('generatedtokens', 'completiontokens', 'outputtokens'))
    selected = [columns.get('timestamp')]
    selected += [next((columns[a] for a in names if a in columns), None) for names in aliases]
    if not all(selected):
        raise ValueError(f'{fmt} trace needs timestamp, input-token and output-token columns; got {fieldnames}')
    return fmt, selected, columns


def _rows(path, trace_format):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fmt, (ts, prompt, output), columns = _columns(reader.fieldnames, trace_format)
        aware = None
        for index, row in enumerate(reader, 1):
            try:
                if None in row:
                    raise ValueError('too many CSV fields')
                if fmt == 'burstgpt':
                    when = _number(row[ts], 'Timestamp')
                    timestamp = row[ts]
                else:
                    parsed = parse_timestamp(row[ts])
                    is_aware = parsed.tzinfo is not None
                    if aware is not None and aware != is_aware:
                        raise ValueError('mixed timezone-aware and naive timestamps')
                    aware = is_aware
                    epoch = dt.datetime(1970, 1, 1, tzinfo=parsed.tzinfo)
                    when = (parsed - epoch).total_seconds()
                    timestamp = parsed.isoformat()
                p = _number(row[prompt], 'input tokens', integer=True)
                o = _number(row[output], 'output tokens', integer=True)
                if p < 1 and o > 0:
                    raise ValueError('input tokens must be positive')
                labels = {label: row.get(columns[key], '') for key, label in (
                    ('model', 'source_model'), ('sessionid', 'source_session_id'), ('logtype', 'source_log_type')) if key in columns}
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise ValueError(f'{path}: CSV line {reader.line_num}: {exc}') from exc
            yield dict(time_s=when, source_timestamp=timestamp, source_row=index,
                       prompt_tokens=p, output_tokens=o, **labels), fmt


def read_trace(path: Path, day=0, hours=24.0, trace_format='auto', require_full_window=False, busiest_window=False):
    """Scan without retaining other days; source_row is a 1-based data-row index."""
    first = last = None
    count = failed = 0
    fmt = trace_format
    for row, fmt in _rows(path, trace_format):
        count += 1
        first = row['time_s'] if first is None else min(first, row['time_s'])
        last = row['time_s'] if last is None else max(last, row['time_s'])
        failed += row['output_tokens'] == 0
    if first is None:
        raise ValueError(f'{path}: trace contains no data rows')
    # BurstGPT timestamps are already seconds from the first day's midnight.
    origin = 0.0 if fmt == 'burstgpt' else math.floor(first / 86400) * 86400
    start = origin + day * 86400
    selected_start_hour = 0
    if busiest_window:
        if not float(hours).is_integer():
            raise ValueError('Busiest window requires a whole number of hours')
        if not 1 <= hours <= 24: raise ValueError('Busiest window must fit within one day')
        hourly = [0] * 24
        for row, _ in _rows(path, trace_format):
            if start <= row['time_s'] < start + 86400 and row['output_tokens'] > 0:
                hourly[int((row['time_s'] - start) // 3600)] += 1
        selected_start_hour = max(range(25 - int(hours)), key=lambda h: sum(hourly[h:h + int(hours)]))
        start += selected_start_hour * 3600
    end = start + hours * 3600
    spans_window = first <= start and last >= end
    if require_full_window and not spans_window:
        raise ValueError(f'{path}: observations do not span the whole selected window '
                         f'(day {day}, {hours:g} h); choose an interior day/window')
    rows = []
    selected_failed = 0
    for row, _ in _rows(path, trace_format):
        if start <= row['time_s'] < end:
            if row['output_tokens'] == 0:
                selected_failed += 1
            else:
                rows.append(dict(row, offset_s=row['time_s'] - start))
    rows.sort(key=lambda row: (row['offset_s'], row['source_row']))
    if not rows:
        raise ValueError(f'{path}: no successful requests on day {day} in the selected window')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    def label(seconds):
        if fmt == 'burstgpt':
            return f'relative_seconds:{seconds:g}'
        return (dt.datetime(1970, 1, 1) + dt.timedelta(seconds=seconds)).isoformat()
    meta = dict(selected_start_hour=selected_start_hour, busiest_window=busiest_window, source_path=str(path), source_sha256=digest.hexdigest(), trace_format=fmt,
                source_request_count=count, source_failed_count=failed,
                selected_source_count=len(rows), selected_failed_count=selected_failed,
                observed_start=label(first), observed_end=label(last),
                window_start=label(start), window_end=label(end),
                observations_span_window=spans_window,
                timestamp_basis='relative local seconds' if fmt == 'burstgpt' else
                ('UTC' if '+' in rows[0]['source_timestamp'][10:] else 'source clock; timezone unspecified'),
                gaps_mean='no observations; not confirmed idle')
    return rows, meta


def rate_profile(rows, hours, scale=1.0, bin_sec=60):
    rates = [0.0] * max(1, math.ceil(hours * 3600 / bin_sec))
    for row in rows:
        rates[int(row['offset_s'] // bin_sec)] += scale / bin_sec
    def rate(t):
        if t < 0 or t >= hours * 3600:
            return 0.0
        return rates[min(int(t // bin_sec), len(rates) - 1)]
    return rate


def replay_requests(rows, scale, compress, seed):
    rng = random.Random(seed)
    copies = math.floor(scale)
    fraction = scale - copies
    result = []
    for row in rows:
        n = copies + (rng.random() < fraction if fraction else 0)
        for replica in range(n):
            result.append(dict(row, planned_s=row['offset_s'] / compress, replica=replica))
    return result


def clip_tokens(prompt, output, context, output_cap=None):
    """Apply the explicit output cap, then proportionally fit the context."""
    original_output = output
    reasons = []
    if output_cap is not None and output > output_cap:
        output = output_cap
        reasons.append('explicit_output_cap')
    if prompt + output > context:
        prompt = max(1, min(context - 1, context * prompt // (prompt + output)))
        output = context - prompt
        # Rounding must not increase either original target.
        output = min(output, original_output, output_cap or original_output)
        reasons.append('context_budget')
    return prompt, output, reasons


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(min=None, median=None, p95=None, max=None)
    return dict(min=values[0], median=values[len(values) // 2],
                p95=values[max(0, math.ceil(len(values) * .95) - 1)], max=values[-1])


def describe_requests(requests, hours, compress):
    counts = [0] * math.ceil(hours)
    minute_counts = {}
    wall_counts = {}
    clipped = {}
    for row in requests:
        counts[min(int(row['planned_s'] * compress // 3600), len(counts) - 1)] += 1
        minute = int(row['planned_s'] * compress // 60)
        minute_counts[minute] = minute_counts.get(minute, 0) + 1
        wall_minute = int(row['planned_s'] // 60)
        wall_counts[wall_minute] = wall_counts.get(wall_minute, 0) + 1
        for reason in row.get('clipping_reasons', []):
            clipped[reason] = clipped.get(reason, 0) + 1
    return dict(hourly_counts=counts, peak_requests_per_minute=max(minute_counts.values(), default=0),
                peak_wall_requests_per_minute=max(wall_counts.values(), default=0),
                original_prompt_tokens=distribution([r['prompt_tokens'] for r in requests]),
                original_output_tokens=distribution([r['output_tokens'] for r in requests]),
                submitted_prompt_tokens=distribution([r['submitted_prompt_tokens'] for r in requests]),
                submitted_output_tokens=distribution([r['submitted_output_tokens'] for r in requests]),
                clipped_requests=sum(bool(r.get('clipping_reasons')) for r in requests),
                clipping_reasons=clipped)
