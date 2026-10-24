"""Preparation and measured actor coordination for the Gamma 2 research suite."""
from __future__ import annotations
import argparse
import asyncio
import csv
import io
import json
import os
import random
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid
from .research_assets import digest, prepare, verify, write_json

ROOT=Path('/srv/pai/research')


def gpu_inventory():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name', '--format=csv,noheader'],text=True)
    return {int(row[0]):{'uuid':row[1].strip(),'pci_bus_id':row[2].strip(),'name':row[3].strip()}
            for row in csv.reader(io.StringIO(text))}


def save_mapping(path, selection):
    inventory=gpu_inventory();mapping={}
    for item in selection.split(','):
        index,label=item.split(':');index=int(index)
        if index not in inventory or index in mapping or label not in ('GPU1','GPU2','GPU3','GPU4'):
            raise ValueError(f'Invalid or duplicate mapping {item}')
        mapping[index]=dict(inventory[index],daq_label=label)
    if len(mapping)!=4 or len({v['daq_label'] for v in mapping.values()})!=4:
        raise ValueError('Map each of the four physical GPUs to a distinct verified DAQ label')
    write_json(path,{'schema':1,'verified':True,'gpus':mapping,'verified_at_epoch':time.time()})


def mapped_gpus(path, indices, *, check_hardware=False):
    data=json.loads(Path(path).read_text())
    if data.get('verified') is not True: raise ValueError('Verify GPU-to-DAQ wiring before research collection')
    if len(set(indices))!=len(indices) or not indices: raise ValueError('GPU assignment must be nonempty and distinct')
    rows=[data['gpus'][str(i)] for i in indices]
    if len({r['uuid'] for r in rows})!=len(rows) or len({r['daq_label'] for r in rows})!=len(rows):
        raise ValueError('Duplicate UUID or DAQ channel in mapping')
    if check_hardware:
        actual=gpu_inventory()
        for i,row in zip(indices,rows):
            if actual.get(i,{}).get('uuid')!=row['uuid']: raise ValueError(f'GPU mapping changed at index {i}')
    return rows


def preflight(campaign, selected, *, hardware=False):
    root=Path(campaign['research_assets']);lock=verify(root)
    required={'resnet18-cifar.pt','calibration.json','qa_128_tokenized.json',
              'summary_512_tokenized.json','code_512_tokenized.json'}
    if not required.issubset(lock['files']): raise ValueError('Run fit-vision and calibrate, then seal assets first')
    for run in selected:
        mapped_gpus(campaign['gpu_map'],run['gpu_indices'],check_hardware=hardware)
        if not run.get('research') and '--trace' not in run['workload']: raise ValueError('Research run has no task')
    # Refuse other GPU compute processes, except a server explicitly managed by
    # this invocation. Called before starting any owned servers or actors.
    if hardware:
        text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        if text: raise ValueError('GPU compute processes already running; stop the earlier campaign/server first:\n'+text)
    if hardware:
        subprocess.run([campaign.get('research_python', sys.executable), '-c',
                        'import torch, torchvision, transformers; assert torch.cuda.is_available(), \"CUDA unavailable\"'], check=True, timeout=60)
    return lock


def stop_process(proc):
    if proc.poll() is not None: return
    try: os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError: return
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait(timeout=10)


class Session:
    """Load all actors outside acquisition; START carries the real run directory."""
    def __init__(self,campaign,run,log_dir):
        self.directory=Path(log_dir)/'actors'/f"{run['name']}_{uuid.uuid4().hex}"
        self.directory.mkdir(parents=True)
        self.procs=[]; self.handles=[]
        self.python=campaign.get('research_python',sys.executable)
        root=Path(campaign['research_assets'])
        spec=dict(run['research'],seconds=run['workload_seconds'],assets=str(root),run_name=run['name'],
                  gpu_assignment=mapped_gpus(campaign['gpu_map'],run['gpu_indices']),
                  assets_lock_sha256=digest(root/'assets.lock.json'),purpose=run.get('purpose'),
                  experiment_fingerprint=run.get('_fingerprint'),
                  server=campaign['servers'].get(run.get('server')),
                  software=lock_software(root))
        write_json(self.directory/'spec.json',spec)
        try:
            for i,actor_spec in enumerate(spec['actors']):
                physical=actor_spec['gpu']
                if physical not in run['gpu_indices']: raise ValueError('Actor uses an unmeasured GPU')
                row=mapped_gpus(campaign['gpu_map'],[physical])[0]
                handle=(self.directory/f'actor_{i}.log').open('w');self.handles.append(handle)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=row['uuid'],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
                self.procs.append(subprocess.Popen([self.python,'-m','pai_workloads.research','actor',
                    '--session',str(self.directory),'--index',str(i)],env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True))
            write_json(self.directory/'processes.json',{'pids':[p.pid for p in self.procs]})
            deadline=time.monotonic()+1800
            while not all((self.directory/f'ready_{i}').exists() for i in range(len(self.procs))):
                for i,proc in enumerate(self.procs):
                    if proc.poll() is not None: raise RuntimeError(f'Actor {i} preparation failed; see {self.directory}')
                if time.monotonic()>deadline: raise RuntimeError('Actor preparation timed out')
                time.sleep(.2)
        except BaseException:
            self.close(); raise
    def workload(self):
        return [self.python,'-m','pai_workloads.research','signal','--session',str(self.directory)]
    def close(self):
        for proc in self.procs: stop_process(proc)
        for handle in self.handles: handle.close()


def actor(directory,index):
    from .research_tasks import prepare_task, Recorder
    spec=json.loads((directory/'spec.json').read_text()); actor_spec=spec['actors'][index]
    root=Path(spec['assets']);lock=json.loads((root/'assets.lock.json').read_text())
    task=prepare_task(actor_spec,root,lock)
    (directory/f'ready_{index}').touch()
    deadline=time.monotonic()+1920
    while not (directory/'start.json').exists():
        if time.monotonic()>deadline: raise RuntimeError('No acquisition start within five minutes')
        time.sleep(.05)
    start=json.loads((directory/'start.json').read_text())
    output=Path(start['run_dir'])/'workload'/f'actor_{index}'
    rec=Recorder(output,actor_spec)
    try:
        delay=float(actor_spec.get('delay_s',0))
        time.sleep(max(0,start['monotonic']+delay-time.monotonic()))
        end=start['monotonic']+spec['seconds'];rec.event('start',scheduled_monotonic=start['monotonic'],delay_s=delay)
        cycle=actor_spec.get('cycle_seconds');active=actor_spec.get('active_seconds',cycle)
        number=0; rng=random.Random(actor_spec['seed'])
        while time.monotonic()<end:
            seconds=min(float(active or spec['seconds']),end-time.monotonic())
            if task is None: time.sleep(seconds)
            else:
                child=Recorder(output/f'cycle_{number}',actor_spec)
                try: task.run(seconds,child)
                finally: child.close()
            number+=1
            if not cycle: break
            target=start['monotonic']+delay+number*cycle+rng.uniform(0,actor_spec.get('jitter_seconds',0))
            time.sleep(max(0,min(end,target)-time.monotonic()))
        rec.event('completed');write_json(directory/f'done_{index}.json',{'exit':0})
    except BaseException as exc:
        rec.event('error',error=str(exc));write_json(directory/f'done_{index}.json',{'exit':1,'error':str(exc)})
        raise
    finally: rec.close()


def signal_run(directory):
    run_dir=os.environ.get('PAI_RUN_DIR')
    if not run_dir: raise ValueError('Actor signal must run inside pai hardware')
    spec=json.loads((directory/'spec.json').read_text());dest=Path(run_dir)/'workload';dest.mkdir(parents=True,exist_ok=True)
    write_json(dest/'meta.json',dict(spec,workload='pai-research',measurement_scope='assigned GPUs, including their idle gaps',
                                  outputs='actor_*/cycle_*/',controller_session=str(directory)))
    shutil.copyfile(Path(spec['assets'])/'assets.lock.json',dest/'assets.lock.json')
    calibration=Path(spec['assets'])/'calibration.json'
    if calibration.exists(): shutil.copyfile(calibration,dest/'calibration.json')
    write_json(directory/'start.json',{'run_dir':run_dir,'monotonic':time.monotonic(),'epoch':time.time()})
    deadline=time.monotonic()+spec['seconds']+115
    pids=json.loads((directory/'processes.json').read_text())['pids']
    try:
        while time.monotonic()<deadline:
            states=[json.loads(p.read_text()) for p in sorted(directory.glob('done_*.json'))]
            if any(s['exit'] for s in states): raise RuntimeError(f'Actor failed: {states}')
            if len(states)==len(spec['actors']): return 0
            for i,pid in enumerate(pids):
                if (directory/f'done_{i}.json').exists(): continue
                try:
                    os.kill(pid,0)
                    procstat=Path(f'/proc/{pid}/stat')
                    if procstat.exists() and procstat.read_text().split(') ',1)[1].startswith('Z'):
                        raise ProcessLookupError
                except ProcessLookupError:
                    raise RuntimeError(f'Actor {i} exited without a completion record')
            time.sleep(.2)
        raise RuntimeError('Actors exceeded the requested window and drain allowance')
    finally:
        # Stop every actor before pai begins finalizing a failed measurement.
        for index,pid in enumerate(pids):
            if (directory/f'done_{index}.json').exists(): continue
            try:
                command = Path(f'/proc/{pid}/cmdline')
                if command.exists() and str(directory).encode() not in command.read_bytes():
                    continue  # Exited actor or reused PID; never signal an unrelated process.
                os.killpg(pid,signal.SIGTERM)
            except ProcessLookupError: pass
            except PermissionError as exc:
                print(f'[research] Actor cleanup deferred to its owner: {exc}',file=sys.stderr)
        # Copy preparation diagnostics too, even if an actor failed.
        for path in directory.glob('actor_*.log'): shutil.copyfile(path,dest/path.name)


def calibrate(root,url,seconds):
    from .research_tasks import LLM, Recorder
    lock=json.loads((root/'assets.lock.json').read_text());profiles={}
    for family,prompt,output in [('synthetic',p,o) for p in (128,512,2048) for o in (32,128,1024)]+[(f,256,128 if f=='qa' else 512) for f in ('qa','summary','code')]:
        key=family if family!='synthetic' else f'synthetic_{prompt}_{output}'
        spec={'kind':'llm','family':family,'prompt_tokens':prompt,'output_tokens':output,'seed':17,'url':url}
        task=LLM(spec,root,lock); rec=Recorder(root/'calibration_logs'/key,spec)
        async def measure():
            completed=0;start=time.monotonic()
            async def client(index):
                nonlocal completed
                i=index
                while time.monotonic()-start<seconds:
                    payload,_=task.payload(i)
                    result=await asyncio.to_thread(__import__('pai_workloads.nhpp_load',fromlist=['post_json']).post_json,url+'/completions',payload,90)
                    if result.get('error') or not result.get('choices'): raise ValueError(str(result))
                    completed+=1;i+=4;rec.event('response',client=index,usage=result.get('usage'))
            await asyncio.gather(*(client(i) for i in range(4)))
            elapsed=time.monotonic()-start
            return {'capacity_rps':completed/elapsed,'requests':completed,'elapsed_s':elapsed,'concurrency':4}
        try: profiles[key]=asyncio.run(measure())
        finally: rec.close()
    write_json(root/'calibration.json',{'profiles':profiles,'url':url,'model_revision':lock['models']['qwen']['revision'],
                                       'measured_at_epoch':time.time(),'clock':'monotonic','seconds_per_profile':seconds,'gpus':gpu_inventory()})


def fit_vision(root,epochs):
    from .research_tasks import TorchTask, Recorder
    spec={'kind':'train','seed':17,'batch':128,'epochs':epochs,'preparation':True}
    task=TorchTask(spec,root,json.loads((root/'assets.lock.json').read_text()))
    rec=Recorder(root/'vision_preparation',spec)
    # Preparation has no DAQ and is not a dataset run. Do not sleep after training.
    # A generous bound permits fitting, but completion is checked below.
    try: task.run(7200,rec)
    finally: rec.close()
    events=[json.loads(s) for s in (rec.root/'events.jsonl').read_text().splitlines()]
    if not any(e['kind']=='epoch' and e['epoch']==epochs-1 and e['complete'] for e in events):
        raise RuntimeError('Vision preparation did not finish its epochs')
    shutil.copyfile(rec.root/'final_model.pt',root/'resnet18-cifar.pt')


def seal(root):
    lock=json.loads((root/'assets.lock.json').read_text())
    for name in ('resnet18-cifar.pt','calibration.json'): lock['files'][name]=digest(root/name)
    for path in root.glob('*_tokenized.json'): lock['files'][path.name]=digest(path)
    write_json(root/'assets.lock.json',lock)


def reclaim_spools(records):
    """The VM independently rechecks process ownership and both data copies."""
    for record in records:
        directory = record.get('run_dir')
        if not directory or record.get('spool_reclaimed'): continue
        path = Path(directory) / 'manifest.json'
        if not path.exists(): continue
        data = json.loads(path.read_text())
        if data.get('status') != 'completed': continue
        if data.get('archive_status') == 'transfer_pending':
            subprocess.run(['pai','archive','status',directory],check=True,timeout=120)
            data = json.loads(path.read_text())
        if data.get('archive_status') == 'archived_verified':
            subprocess.run(['pai','runs','prune-spool',directory],check=True,timeout=900)
            record['spool_reclaimed'] = True


def lock_software(root):
    lock=json.loads((root/'assets.lock.json').read_text())
    return lock.get('packages', {})


def fingerprint(campaign, run):
    import hashlib
    config = Path(campaign['pipeline']) / 'configs' / run['config']
    package = Path(__file__).parent
    workload_sources = {p.name:digest(p) for p in package.glob('*.py')}
    hardware = Path(campaign['pipeline']) / 'gpu_power_monitor'
    measurement_sources = {p.name:digest(p) for p in hardware.glob('*.py')}
    data = {'run': {k:v for k,v in run.items() if not k.startswith('_')},
            'servers':campaign['servers'], 'assets':digest(Path(campaign['research_assets'])/'assets.lock.json'),
            'mapping':digest(campaign['gpu_map']), 'acquisition_config':digest(config),
            'workload_sources':workload_sources, 'measurement_sources':measurement_sources}
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('prepare','verify','fit-vision','calibrate','seal'):
        p=sub.add_parser(name);p.add_argument('--assets',type=Path,default=ROOT)
        if name=='fit-vision':p.add_argument('--epochs',type=int,default=5)
        if name=='calibrate':
            p.add_argument('--url',default='http://127.0.0.1:8001/v1');p.add_argument('--seconds',type=float,default=60)
    p=sub.add_parser('smoke-plan'); p.add_argument('--campaign',type=Path,default=Path('/opt/pai/pai-workloads/campaigns/gamma2-research.yaml')); p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('map');p.add_argument('--output',type=Path,default=ROOT/'gpu-map.json')
    p.add_argument('--confirmed-wiring',required=True,help='Physically verified NVIDIA index:DAQ label pairs, e.g. 0:GPU1,1:GPU2,2:GPU3,3:GPU4')
    for name in ('actor','signal'):
        p=sub.add_parser(name);p.add_argument('--session',type=Path,required=True)
        if name=='actor':p.add_argument('--index',type=int,required=True)
    args=parser.parse_args(argv)
    def interrupted(signum, frame): raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, interrupted)
    old_umask = os.umask(0o002)
    try:
        if args.command=='smoke-plan':
            from .campaign import load_campaign
            c=load_campaign(args.campaign)
            representatives=[]; kinds=set()
            for run in c['runs']:
                actors=run.get('research',{}).get('actors',[])
                kind=(actors[0]['kind'] + ('_'+actors[0].get('architecture','lstm') if actors[0]['kind']=='forecast' else '_'+actors[0].get('family','synthetic') if actors[0]['kind']=='llm' else '')) if len(actors)==1 else ('four_mixed' if len({a['kind'] for a in actors})>1 else 'four') if len(actors)==4 else None
                if kind is None or kind in kinds: continue
                kinds.add(kind); run['name']='g2_research_smoke_'+kind; run['workload_seconds']=15;run['test']=True
                for a in actors:
                    a.pop('delay_s',None); a.pop('cycle_seconds',None); a.pop('active_seconds',None); a.pop('jitter_seconds',None)
                    if a['kind']=='llm':a.pop('gap_s',None); a['rate_rps']=1; a.pop('load',None)
                representatives.append(run)
            c['runs']=representatives;c['cooldown_sec']=0;c['reclaim_verified_spool']=False
            args.output.write_text(json.dumps(c,indent=2)+'\n')
        elif args.command=='prepare': prepare(args.assets)
        elif args.command=='verify':verify(args.assets)
        elif args.command=='map':save_mapping(args.output,args.confirmed_wiring)
        elif args.command=='actor':actor(args.session,args.index)
        elif args.command=='signal':return signal_run(args.session)
        elif args.command=='fit-vision':fit_vision(args.assets,args.epochs)
        elif args.command=='calibrate':
            if args.seconds<10:raise ValueError('Calibration needs at least 10 seconds per profile')
            calibrate(args.assets,args.url,args.seconds)
        elif args.command=='seal':seal(args.assets)
        return 0
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        print(f'[research] {exc}',file=sys.stderr);return 2
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, old)
        os.umask(old_umask)

if __name__=='__main__':raise SystemExit(main())
