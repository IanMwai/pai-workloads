import json
import pytest
from pai_workloads import nhpp_load as n
from pai_workloads.traces import read_trace


def test_busy_window_selects_arrivals_without_rescaling(tmp_path):
    path=tmp_path/'trace.csv'
    path.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\n'
        '2024-01-01 00:00:00,8,4\n2024-01-02 00:00:00,8,4\n'
        '2024-01-02 18:00:00,16,6\n2024-01-02 18:30:00,32,7\n2024-01-02 19:30:00,64,9\n'
        '2024-01-03 00:00:00,8,4\n')
    rows,meta=read_trace(path,day=1,hours=2,require_full_window=True,busiest_window=True)
    assert meta['selected_start_hour']==18
    assert [(r['offset_s'],r['prompt_tokens'],r['output_tokens']) for r in rows]==[(0,16,6),(1800,32,7),(5400,64,9)]


def test_replay_cache_reuses_plan_but_rejects_source_or_option_changes(tmp_path,monkeypatch):
    path=tmp_path/'trace.csv';cache=tmp_path/'plan.json'
    path.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:01:00,8,4\n')
    command=['--trace',str(path),'--plan-cache',str(cache),'--hours','1']
    a=n.build_parser().parse_args(command);n.plan(a)
    b=n.build_parser().parse_args(command)
    monkeypatch.setattr(n,'read_trace',lambda *a,**kw:pytest.fail('parsed source again'))
    n.plan(b);assert b._requests==a._requests
    changed=n.build_parser().parse_args(command+['--rate-scale','.5'])
    with pytest.raises(ValueError,match='no longer matches'):n.plan(changed)
    path.write_text(path.read_text()+'2024-01-01 00:02:00,8,4\n')
    with pytest.raises(ValueError,match='no longer matches'):n.plan(n.build_parser().parse_args(command))
