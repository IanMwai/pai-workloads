"""Offline checks for data scope, actor lifetime and research resumption."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
from pai_workloads import research as r, research_assets as assets, campaign as c


def mapping(tmp_path):
    path=tmp_path/'gpu-map.json'
    assets.write_json(path,{'verified':True,'gpus':{str(i):{'uuid':f'GPU-{i}', 'daq_label':f'GPU{i+1}'} for i in range(4)}})
    return path


def test_mapping_keeps_nvml_zero_based_and_daq_labels_separate(tmp_path,monkeypatch):
    path=mapping(tmp_path)
    rows=r.mapped_gpus(path,[1,3])
    assert [v['daq_label'] for v in rows]==['GPU2','GPU4']
    assert [v['uuid'] for v in rows]==['GPU-1','GPU-3']
    monkeypatch.setattr(r,'gpu_inventory',lambda:{1:{'uuid':'GPU-CHANGED'}})
    with pytest.raises(ValueError,match='changed'):r.mapped_gpus(path,[1],check_hardware=True)
    with pytest.raises(ValueError,match='distinct'):r.mapped_gpus(path,[1,1])


def test_confirmed_wiring_cannot_duplicate_a_daq_pair(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'gpu_inventory',lambda:{i:{'uuid':f'GPU-{i}'} for i in range(4)})
    with pytest.raises(ValueError):r.save_mapping(tmp_path/'map','0:GPU1,1:GPU1,2:GPU3,3:GPU4')


def test_only_assigned_channels_are_forwarded(tmp_path):
    camp={'pipeline':str(tmp_path),'research_assets':str(tmp_path),'gpu_map':str(mapping(tmp_path))}
    command=c.pai_command(camp,{'name':'single','gpu_indices':[1]},['true'])
    assert command[command.index('--gpus')+1]=='GPU2'
    assert command[command.index('--nvml-gpus')+1]=='GPU-1'
    command=c.pai_command(camp,{'name':'four','gpu_indices':[0,1,2,3]},['true'])
    assert command[command.index('--gpus')+1]=='GPU1,GPU2,GPU3,GPU4'


def test_campaign_has_all_families_distinct_seeds_and_bounded_windows():
    path=Path(__file__).resolve().parents[1]/'campaigns/gamma2-research.yaml'
    camp=c.load_campaign(path)
    assert len(camp['runs'])==115 and camp['stop_on_failure']
    assert camp['reclaim_verified_spool'] and camp['preflight_traces']
    names=[x['name'] for x in camp['runs']];assert len(set(names))==len(names)
    assert sum(x['workload_seconds'] for x in camp['runs'])==103.75*3600
    kinds=set()
    for run in camp['runs']:
        assert run['config']=='research.yaml'
        actors=run.get('research',{}).get('actors',[])
        if actors:
            assert set(run['gpu_indices'])=={a['gpu'] for a in actors}
            kinds.update(a['kind'] for a in actors)
        else:
            assert '--trace-mode replay' in run['workload'] and '--rate-scale 1' in run['workload']
            assert '--day 1' in run['workload'] and '--plan-cache' in run['workload']
    assert kinds=={'idle','llm','embedding','vision','train','forecast'}
    for seed in (17,29,41):assert any(name.endswith(f'_s{seed}') for name in names)
    assert '--no-enable-prefix-caching' in camp['servers']['qwen7b']['command']


def test_actor_cannot_run_on_unmeasured_gpu(tmp_path):
    root=tmp_path/'assets';root.mkdir();assets.write_json(root/'assets.lock.json',{'files':{},'models':{}})
    camp={'research_assets':str(root),'gpu_map':str(mapping(tmp_path)),'servers':{}}
    run={'name':'bad','gpu_indices':[1],'workload_seconds':1,'research':{'actors':[{'gpu':0,'kind':'idle','seed':17}]}}
    with pytest.raises(ValueError,match='unmeasured'):r.Session(camp,run,tmp_path/'logs')


def test_actor_handshake_holds_window_and_saves_outputs(tmp_path,monkeypatch):
    root=tmp_path/'assets';root.mkdir();assets.write_json(root/'assets.lock.json',{'files':{},'models':{}})
    camp={'research_assets':str(root),'gpu_map':str(mapping(tmp_path)),'servers':{}}
    run={'name':'idle','gpu_indices':[1],'workload_seconds':.4,'research':{'actors':[{'gpu':1,'kind':'idle','seed':17}]}}
    monkeypatch.setenv('PYTHONPATH',str(Path(__file__).resolve().parents[1]))
    session=r.Session(camp,run,tmp_path/'logs')
    output=tmp_path/'run';output.mkdir()
    try:
        assert not (session.directory/'start.json').exists()
        env=dict(os.environ,PAI_RUN_DIR=str(output))
        start=time.monotonic()
        process=subprocess.run(session.workload(),env=env,capture_output=True,text=True,timeout=10)
        assert process.returncode==0,process.stderr
        assert time.monotonic()-start>=.4
        meta=json.loads((output/'workload/meta.json').read_text())
        assert meta['gpu_assignment'][0]['daq_label']=='GPU2'
        events=[json.loads(s) for s in (output/'workload/actor_0/events.jsonl').read_text().splitlines()]
        assert events[-1]['kind']=='completed'
    finally:session.close()
    assert all(p.poll() is not None for p in session.procs)


def test_failed_actor_stops_signal_instead_of_waiting_the_whole_window(tmp_path,monkeypatch):
    assets.write_json(tmp_path/'spec.json',{'seconds':43200,'actors':[{}],'assets':str(tmp_path)})
    assets.write_json(tmp_path/'assets.lock.json',{})
    assets.write_json(tmp_path/'processes.json',{'pids':[]})
    assets.write_json(tmp_path/'done_0.json',{'exit':1,'error':'CUDA failure'})
    monkeypatch.setenv('PAI_RUN_DIR',str(tmp_path/'run'))
    with pytest.raises(RuntimeError,match='CUDA failure'):r.signal_run(tmp_path)


def test_asset_verification_fails_closed_on_changed_data(tmp_path):
    path=tmp_path/'qa.jsonl';path.write_text('original')
    assets.write_json(tmp_path/'assets.lock.json',{'files':{'qa.jsonl':assets.digest(path)},'models':{}})
    assets.verify(tmp_path);path.write_text('changed')
    with pytest.raises(ValueError,match='checksum'):assets.verify(tmp_path)


def test_research_fingerprint_tracks_assets_mapping_and_task_definition(tmp_path):
    configs=tmp_path/'configs';configs.mkdir();(configs/'research.yaml').write_text('raw power')
    assets.write_json(tmp_path/'assets.lock.json',{})
    camp={'pipeline':str(tmp_path),'research_assets':str(tmp_path),'gpu_map':str(mapping(tmp_path)),'servers':{}}
    run={'config':'research.yaml','gpu_indices':[1],'workload_seconds':60,'research':{'actors':[]}}
    before=r.fingerprint(camp,run)
    run['workload_seconds']=120;assert r.fingerprint(camp,run)!=before
    run['workload_seconds']=60
    assets.write_json(tmp_path/'assets.lock.json',{'new':'model_revision'})
    assert r.fingerprint(camp,run)!=before


def test_spool_cleanup_never_selects_failed_or_pending_runs(tmp_path,monkeypatch):
    records=[]
    for status,archive in [('error','archived_verified'),('completed','transfer_pending'),('completed','archived_verified')]:
        d=tmp_path/str(len(records));d.mkdir()
        assets.write_json(d/'manifest.json',{'status':status,'archive_status':archive})
        records.append({'run_dir':str(d)})
    calls=[]
    monkeypatch.setattr(r.subprocess,'run',lambda command,**kw:calls.append(command))
    r.reclaim_spools(records)
    assert len(calls)==2
    assert calls[0][1:3]==['archive','status']
    assert calls[1][1:3]==['runs','prune-spool']
    assert calls[1][-1]==records[-1]['run_dir']


def test_llm_pairs_exact_prompt_lengths_with_saved_responses(tmp_path,monkeypatch):
    import asyncio
    from pai_workloads import research_tasks as tasks
    seen=[]
    def post(url,payload,timeout):
        seen.append((url,payload))
        if url.endswith('/tokenize'):return {'tokens':[11,12,13,14]}
        return {'choices':[{'text':'answer'}],'usage':{'prompt_tokens':len(payload['prompt']),'completion_tokens':32}}
    monkeypatch.setattr(tasks,'post_json',post)
    task=tasks.LLM({'kind':'llm','family':'synthetic','prompt_tokens':512,'output_tokens':32,'seed':17,'rate_rps':10},tmp_path,{})
    one,_=task.payload(0);two,_=task.payload(1)
    assert len(one['prompt'])==512 and one['max_tokens']==32 and one['prompt']!=two['prompt']
    assert task.payload(0)[0]==one
    monkeypatch.setattr(tasks,'thinning',lambda *a:[0,.01])
    rec=tasks.Recorder(tmp_path/'outputs',{})
    try:asyncio.run(task.replay(.02,rec))
    finally:rec.close()
    requests=[json.loads(s) for s in (rec.root/'events.jsonl').read_text().splitlines() if json.loads(s)['kind']=='request']
    assert len(requests)==2 and requests[0]['response']['choices'][0]['text']=='answer'
    assert all(r['queue_delay_s']>=0 and len(r['input_token_ids'])==512 for r in requests)


def test_useful_prompts_log_truncation_and_reference_without_running_code(tmp_path,monkeypatch):
    from pai_workloads import research_tasks as tasks
    assets.write_json(tmp_path/'code.jsonl',{})
    (tmp_path/'code.jsonl').write_text(json.dumps({'source_index':4,'task_id':10,'text':'Write a function','code':'answer','test_list':['assert example()']})+'\n')
    monkeypatch.setattr(tasks,'post_json',lambda *a:{'tokens':list(range(6000))})
    rows=tasks.llm_examples(tmp_path,'code','http://local/v1','qwen',512)
    assert len(rows[0]['tokens'])==3584 and rows[0]['original_tokens']==6000
    assert rows[0]['clipping_reason']=='head_tail_context_limit'
    assert rows[0]['tokens'][:5]==[0,1,2,3,4] and rows[0]['tokens'][-1]==5999
    assert rows[0]['target']['tests']==['assert example()']
    monkeypatch.setattr(tasks,'post_json',lambda *a:pytest.fail('tokenized again'))
    assert tasks.llm_examples(tmp_path,'code','http://local/v1','qwen',512)==rows


def test_llm_server_errors_fail_the_measurement(tmp_path,monkeypatch):
    import asyncio
    from pai_workloads import research_tasks as tasks
    monkeypatch.setattr(tasks,'post_json',lambda url,*a:{'tokens':[1,2]} if url.endswith('/tokenize') else {'error':'server failed'})
    monkeypatch.setattr(tasks,'thinning',lambda *a:[0])
    task=tasks.LLM({'kind':'llm','seed':17},tmp_path,{})
    rec=tasks.Recorder(tmp_path/'outputs',{})
    try:
        with pytest.raises(RuntimeError,match='server failed'):asyncio.run(task.replay(.02,rec))
    finally:rec.close()
    assert 'request_error' in (rec.root/'events.jsonl').read_text()


def test_dead_actor_does_not_leave_a_twelve_hour_signal_wait(tmp_path,monkeypatch):
    assets.write_json(tmp_path/'spec.json',{'seconds':43200,'actors':[{}],'assets':str(tmp_path)})
    assets.write_json(tmp_path/'assets.lock.json',{})
    assets.write_json(tmp_path/'processes.json',{'pids':[999999999]})
    monkeypatch.setenv('PAI_RUN_DIR',str(tmp_path/'run'))
    with pytest.raises(RuntimeError,match='without a completion'):r.signal_run(tmp_path)


def test_smoke_plan_covers_both_forecasters_and_mixed_resources(tmp_path):
    campaign=Path(__file__).resolve().parents[1]/'campaigns/gamma2-research.yaml'
    out=tmp_path/'smoke.json'
    assert r.main(['smoke-plan','--campaign',str(campaign),'--output',str(out)])==0
    data=c.load_campaign(out)
    kinds=[run['name'] for run in data['runs']]
    assert 'g2_research_smoke_forecast_lstm' in kinds and 'g2_research_smoke_forecast_transformer' in kinds
    assert 'g2_research_smoke_four_mixed' in kinds
    assert all(run['test'] and run['workload_seconds']==15 for run in data['runs'])


def test_last_request_failure_interrupts_a_long_idle_tail(tmp_path,monkeypatch):
    import asyncio
    from pai_workloads import research_tasks as tasks
    monkeypatch.setattr(tasks,'post_json',lambda url,*a:{'tokens':[1,2]} if url.endswith('/tokenize') else {'error':'failed'})
    monkeypatch.setattr(tasks,'thinning',lambda *a:[0])
    task=tasks.LLM({'kind':'llm','seed':17},tmp_path,{})
    rec=tasks.Recorder(tmp_path/'outputs',{})
    try:
        with pytest.raises(RuntimeError,match='failed'):asyncio.run(asyncio.wait_for(task.replay(43200,rec),1))
    finally:rec.close()


def test_full_research_dry_run_is_offline_and_preflights_real_trace_fixtures(tmp_path,monkeypatch,capsys):
    from pai_workloads import nhpp_load
    repo=Path(__file__).resolve().parents[1]
    camp=c.load_campaign(repo/'campaigns/gamma2-research.yaml')
    root=tmp_path/'assets';root.mkdir()
    required=['resnet18-cifar.pt','calibration.json','qa_128_tokenized.json','summary_512_tokenized.json','code_512_tokenized.json']
    for name in required:(root/name).write_text('fixture')
    assets.write_json(root/'assets.lock.json',{'files':{n:assets.digest(root/n) for n in required},'models':{}})
    (tmp_path/'configs').mkdir();(tmp_path/'configs/research.yaml').write_text('fixture')
    camp.update(pipeline=str(tmp_path),research_assets=str(root),gpu_map=str(mapping(tmp_path)))
    azure=tmp_path/'azure.csv';azure.write_text('TIMESTAMP,ContextTokens,GeneratedTokens\n2024-01-01 00:00:00,8,4\n2024-01-02 12:00:00,16,8\n2024-01-04 00:00:00,8,4\n')
    burst=tmp_path/'burst.csv';burst.write_text('Timestamp,Request tokens,Response tokens\n0,8,4\n86400,16,8\n172800,8,4\n')
    import shlex
    for run in camp['runs']:
        if '--trace' not in run['workload']:continue
        command=shlex.split(run['workload']); fmt=command[command.index('--trace-format')+1]
        command[command.index('--trace')+1]=str(azure if fmt=='azure' else burst)
        command[command.index('--plan-cache')+1]=str(root/(run['name']+'.json'))
        run['workload']=shlex.join(command)
    path=tmp_path/'research.json';path.write_text(json.dumps(camp))
    checks=[]
    def preflight(command,**kw):
        from types import SimpleNamespace
        checks.append(command)
        return SimpleNamespace(returncode=nhpp_load.main(command[1:]))
    monkeypatch.setattr(c.subprocess,'run',preflight)
    monkeypatch.setattr(r,'gpu_inventory',lambda:pytest.fail('GPU access during offline plan'))
    monkeypatch.setattr(c.Server,'start',lambda *a:pytest.fail('server started during dry run'))
    monkeypatch.setattr(c,'run_one',lambda *a:pytest.fail('measurement started during dry run'))
    assert c.main(['run',str(path),'--dry-run','--log-dir',str(tmp_path/'logs')])==0
    assert len(checks)==3
    assert len(list(root.glob('g2_research*.json')))==3
    assert '115 run(s)' in capsys.readouterr().out
