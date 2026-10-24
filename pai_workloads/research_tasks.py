"""Measured tasks. Imports that need CUDA stay inside preparation functions."""
from __future__ import annotations
import asyncio
import json
import math
import random
import time
from pathlib import Path
from .nhpp_load import post_json, make_prompt, thinning
from .research_assets import digest, write_json


class Recorder:
    def __init__(self, directory, spec):
        self.root = Path(directory); self.root.mkdir(parents=True, exist_ok=True)
        self.log = (self.root / 'events.jsonl').open('w')
        self.start = time.monotonic()
        write_json(self.root / 'spec.json', spec)
    def event(self, kind, **fields):
        self.log.write(json.dumps(dict(kind=kind, wall_epoch=time.time(), elapsed_s=time.monotonic()-self.start, **fields))+'\n')
        self.log.flush()
    def close(self): self.log.close()


def llm_examples(root, family, url, model, max_output):
    root_url = url.removesuffix('/v1')
    if family == 'synthetic':
        result = post_json(root_url + '/tokenize', {'model':model, 'prompt':make_prompt(4096,random.Random(17)),
                                                    'add_special_tokens':False}, 90)
        return result['tokens']
    cached = root / f'{family}_{max_output}_tokenized.json'
    lock_path=root/'assets.lock.json'
    revision=json.loads(lock_path.read_text()).get('models',{}).get('qwen',{}).get('revision') if lock_path.exists() else None
    source_hash=digest(root/f'{family}.jsonl')
    if cached.exists():
        saved=json.loads(cached.read_text())
        if not isinstance(saved,dict) or saved.get('model_revision')!=revision or saved.get('source_sha256')!=source_hash:
            raise ValueError(f'Tokenized prompts changed; remove {cached} and repeat calibration/sealing')
        return saved['requests']
    rows = []
    with (root / f'{family}.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if family == 'qa':
                text = f"Answer the question using the passage.\nPassage: {row['context']}\nQuestion: {row['question']}\nAnswer:"
                target = row['answers']
            elif family == 'summary':
                text = 'Summarize this bill:\n' + row['text'] + '\nSummary:'; target = row['summary']
            else:
                text = 'Write a Python function for this task. Return code only.\n' + row['text'] + '\nPython:\n'
                target = {'code':row['code'], 'tests':row['test_list']}
            tokens = post_json(root_url+'/tokenize', {'model':model,'prompt':text,'add_special_tokens':False},90)['tokens']
            # Keep both ends: instructions/context prefix and question/output cue suffix.
            budget = 4096-max_output
            submitted = tokens if len(tokens)<=budget else tokens[:budget//2] + tokens[-(budget-budget//2):]
            rows.append({'source_index':row['source_index'], 'source_id':row.get('id',row.get('task_id')),
                         'original_tokens':len(tokens), 'tokens':submitted, 'target':target,
                         'clipping_reason':'head_tail_context_limit' if len(submitted)<len(tokens) else None})
    if not rows: raise ValueError(f'No examples for {family}')
    write_json(cached, {'model_revision':revision,'source_sha256':source_hash,'requests':rows})
    return rows


class LLM:
    def __init__(self, spec, root, lock):
        self.spec=spec; self.url=spec.get('url','http://127.0.0.1:8001/v1')
        self.model='Qwen/Qwen2.5-7B-Instruct'
        self.family=spec.get('family','synthetic'); self.output=int(spec.get('output_tokens',128))
        if not 1 <= self.output < 4096 or not 1 <= spec.get('prompt_tokens',256) <= 4096-self.output:
            raise ValueError('LLM input/output token limits must fit the 4096-token context')
        self.examples=llm_examples(root,self.family,self.url,self.model,self.output)
        self.rng=random.Random(spec['seed'])
        self.rate=float(spec.get('rate_rps',.2))
        if spec.get('load'):
            calibration=json.loads((root/'calibration.json').read_text())
            if calibration['model_revision'] != lock['models']['qwen']['revision']:
                raise ValueError('Calibration model revision differs from prepared weights')
            key=self.family if self.family!='synthetic' else f"synthetic_{spec.get('prompt_tokens',256)}_{self.output}"
            self.rate=calibration['profiles'][key]['capacity_rps'] * {'low':.15,'busy':.75}[spec['load']]
    def payload(self, i):
        rng=random.Random(self.spec['seed']+i)
        if self.family=='synthetic':
            prompt=[rng.choice(self.examples) for _ in range(self.spec.get('prompt_tokens',256))]
            provenance={'synthetic':True}
        else:
            row=self.examples[i%len(self.examples)]
            prompt=row['tokens']; provenance={k:v for k,v in row.items() if k!='tokens'}
        return {'model':self.model,'prompt':prompt,'add_special_tokens':False,'max_tokens':self.output,
                'ignore_eos':self.family=='synthetic','stream':False,'seed':self.spec['seed']+i}, provenance
    async def replay(self, seconds, rec):
        start=time.monotonic(); sem=asyncio.Semaphore(4); errors=[]; pending=set(); failure=asyncio.Event()
        arrivals=thinning(lambda t:self.rate,seconds,random.Random(self.spec['seed']))
        rec.event('schedule',requests=len(arrivals),rate_rps=self.rate,window_s=seconds,clock='monotonic')
        async def send(i, planned):
            async with sem:
                sent=time.monotonic(); payload, provenance=self.payload(i)
                try:
                    result=await asyncio.to_thread(post_json,self.url+'/completions',payload,90)
                    if result.get('error') or not result.get('choices'): raise ValueError(str(result))
                    rec.event('request',id=i,scheduled_s=planned,sent_s=sent-start,
                              queue_delay_s=sent-start-planned,completed_s=time.monotonic()-start,
                              submitted_prompt_tokens=len(payload['prompt']),max_tokens=self.output,
                              input_token_ids=payload['prompt'],provenance=provenance,response=result)
                except Exception as exc:
                    errors.append(str(exc)); failure.set(); rec.event('request_error',id=i,error=str(exc))
        def finished(task):
            pending.discard(task)
            if not task.cancelled() and task.exception() is not None:
                errors.append(str(task.exception()));failure.set()
        async def wait_until(target):
            delay=max(0,target-time.monotonic())
            if delay:
                try: await asyncio.wait_for(failure.wait(),delay)
                except asyncio.TimeoutError: pass
            if errors: raise RuntimeError(errors[0])
        try:
            for i,t in enumerate(arrivals):
                await wait_until(start+t)
                task=asyncio.create_task(send(i,t));pending.add(task);task.add_done_callback(finished)
                await asyncio.sleep(0)
            await wait_until(start+seconds)
            if pending: await asyncio.wait_for(asyncio.gather(*pending),110)
            if errors: raise RuntimeError(errors[0])
        finally:
            for task in list(pending): task.cancel()
            if pending: await asyncio.gather(*list(pending),return_exceptions=True)
    def run(self, seconds, rec):
        if self.spec.get('gap_s') is None:
            asyncio.run(self.replay(seconds,rec)); return
        start=time.monotonic(); i=0; gap=self.spec['gap_s']
        while time.monotonic()<start+seconds:
            payload,provenance=self.payload(i); sent=time.monotonic()
            response=post_json(self.url+'/completions',payload,90)
            if response.get('error') or not response.get('choices'): raise ValueError(str(response))
            rec.event('transition_request',id=i,sent_s=sent-start,completed_s=time.monotonic()-start,
                      input_token_ids=payload['prompt'],response=response,requested_idle_gap_s=gap)
            time.sleep(max(0,min(gap,start+seconds-time.monotonic())));i+=1


class TorchTask:
    def __init__(self, spec, root, lock):
        import torch
        import numpy as np
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is required; refusing CPU fallback')
        torch.manual_seed(spec['seed']); torch.cuda.manual_seed_all(spec['seed'])
        self.torch=torch; self.np=np; self.spec=spec; self.root=root
        self.batch=int(spec.get('batch',32)); self.kind=spec['kind']
        self.rng=random.Random(spec['seed'])
        if self.kind=='embedding': self.prepare_embedding(lock)
        elif self.kind in ('vision','train'): self.prepare_vision()
        else: self.prepare_forecast()
        # Finish lazy CUDA work before publishing READY.
        torch.cuda.synchronize()
    def prepare_embedding(self, lock):
        from transformers import AutoTokenizer, AutoModel
        path=lock['models']['embedding']['path']
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModel.from_pretrained(path,local_files_only=True).cuda().eval()
        rows=[json.loads(s) for s in (self.root/'qa.jsonl').read_text().splitlines()]
        self.references=[r['id'] for r in rows]
        self.query_order=list(range(len(rows)));self.rng.shuffle(self.query_order)
        self.inputs=self.tokenizer(['query: '+r['question'] for r in rows],padding='max_length',
                                   truncation=True,max_length=128,return_tensors='pt')
        # Corpus of real passages with the same pinned source IDs; encode once before measurement.
        passages=self.tokenizer(['passage: '+r['context'] for r in rows[:2048]],padding='max_length',
                                truncation=True,max_length=512,return_tensors='pt')
        self.corpus=[]
        with self.torch.inference_mode():
            for i in range(0,len(passages['input_ids']),32):
                self.corpus.append(self.encode({k:v[i:i+32].cuda() for k,v in passages.items()}))
        self.corpus=self.torch.cat(self.corpus)
        self.model(**{k:v[:1].cuda() for k,v in self.inputs.items()})
    def encode(self, batch):
        out=self.model(**batch).last_hidden_state
        mask=batch['attention_mask'].unsqueeze(-1)
        vec=(out*mask).sum(1)/mask.sum(1).clamp(min=1)
        return self.torch.nn.functional.normalize(vec,dim=1)
    def prepare_vision(self):
        from torchvision.models import resnet18
        torch=self.torch; train=self.kind=='train'
        self.model=resnet18(weights=None)
        self.model.load_state_dict(torch.load(self.root/'resnet18-imagenet.pt',map_location='cpu',weights_only=True))
        self.model.fc=torch.nn.Linear(self.model.fc.in_features,10)
        if not train:
            # A trained CIFAR classifier is required for meaningful predictions.
            self.model.load_state_dict(torch.load(self.root/'resnet18-cifar.pt',map_location='cpu',weights_only=True))
        self.model.cuda().train(train)
        split='train' if train else 'test'
        self.images=self.np.load(self.root/f'cifar_{split}_images.npy',mmap_mode='r')
        self.labels=self.np.load(self.root/f'cifar_{split}_labels.npy',mmap_mode='r')
        self.image_order=list(range(len(self.images)));self.rng.shuffle(self.image_order)
        self.optimizer=torch.optim.SGD(self.model.parameters(),lr=.01,momentum=.9) if train else None
        self.model.eval()
        self.model(self.vision_batch([0,1])[0]); self.torch.cuda.synchronize()
        self.model.train(train)
    def vision_batch(self, indices):
        torch=self.torch
        x=torch.tensor(self.images[indices].copy(),device='cuda').permute(0,3,1,2).float()/255
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        return (x-mean)/std,torch.tensor(self.labels[indices].copy(),device='cuda',dtype=torch.long)
    def prepare_forecast(self):
        torch=self.torch
        values=self.np.load(self.root/'electricity.npy')
        times=json.loads((self.root/'electricity_times.json').read_text())
        train=self.np.array([t.startswith('2012') for t in times])
        self.mean=values[train].mean(0); self.std=values[train].std(0).clip(min=1e-6)
        self.values=torch.tensor((values-self.mean)/self.std)
        self.train_indices=[i for i in range(168,len(times)-24) if times[i].startswith('2012') and times[i+23].startswith('2012')]
        self.validation_indices=[i for i in range(168,len(times)-24,24) if times[i].startswith('2013') and times[i+23].startswith('2013')]
        self.test_indices=[i for i in range(168,len(times)-24,24) if times[i].startswith('2014') and times[i+23].startswith('2014')]
        self.times=times; n=values.shape[1]
        class Forecaster(torch.nn.Module):
            def __init__(self, architecture):
                super().__init__(); self.arch=architecture
                if architecture=='lstm': self.encoder=torch.nn.LSTM(n,128,batch_first=True); width=128
                else:
                    self.projection=torch.nn.Linear(n,64)
                    self.encoder=torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(64,4,128,dropout=.1,batch_first=True),2)
                    position=torch.arange(168)[:,None]; div=torch.exp(torch.arange(0,64,2)*(-math.log(10000)/64))
                    pe=torch.zeros(168,64); pe[:,0::2]=torch.sin(position*div);pe[:,1::2]=torch.cos(position*div)
                    self.register_buffer('position',pe); width=64
                self.head=torch.nn.Linear(width,24*n)
            def forward(self,x):
                if self.arch=='lstm': z=self.encoder(x)[0][:,-1]
                else: z=self.encoder(self.projection(x)+self.position)[ :,-1]
                return self.head(z).reshape(-1,24,n)
        self.model=Forecaster(self.spec.get('architecture','lstm')).cuda()
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=.001)
        self.model(self.values[:168][None].cuda())
    def run(self, seconds, rec):
        torch=self.torch; start=time.monotonic(); deadline=start+seconds
        if self.kind=='embedding':
            i=0
            with torch.inference_mode():
                while time.monotonic()<deadline:
                    indices=[self.query_order[(i+j)%len(self.references)] for j in range(self.batch)]
                    batch={k:v[indices].cuda() for k,v in self.inputs.items()}
                    vec=self.encode(batch); scores,top=(vec@self.corpus.T).topk(5)
                    rec.event('retrieval',source_ids=[self.references[j] for j in indices],
                              corpus_source_ids=[[self.references[j] for j in row] for row in top.cpu().tolist()],
                              scores=scores.cpu().tolist());i+=self.batch
            return
        if self.kind=='vision':
            i=0
            with torch.inference_mode():
                while time.monotonic()<deadline:
                    indices=[self.image_order[(i+j)%len(self.images)] for j in range(self.batch)]
                    x,y=self.vision_batch(indices);pred=self.model(x).argmax(1)
                    rec.event('prediction',source_indices=indices,predictions=pred.cpu().tolist(),targets=y.cpu().tolist());i+=self.batch
            return
        next_checkpoint=start+float(self.spec.get('checkpoint_sec',0) or 1e100)
        epochs=int(self.spec.get('epochs',20)); rng=random.Random(self.spec['seed']);step=0
        for epoch in range(epochs):
            if time.monotonic()>=deadline: break
            indices=list(range(len(self.images))) if self.kind=='train' else list(self.train_indices)
            rng.shuffle(indices); self.model.train(); finished=True
            for offset in range(0,len(indices),self.batch):
                if time.monotonic()>=deadline: finished=False; break
                ids=indices[offset:offset+self.batch]
                if self.kind=='train': x,y=self.vision_batch(ids)
                else:
                    x=torch.stack([self.values[i-168:i] for i in ids]).cuda()
                    y=torch.stack([self.values[i:i+24] for i in ids]).cuda()
                self.optimizer.zero_grad(set_to_none=True); pred=self.model(x)
                loss=torch.nn.functional.cross_entropy(pred,y) if self.kind=='train' else torch.nn.functional.mse_loss(pred,y)
                loss.backward();self.optimizer.step();step+=1
                rec.event('training_step',epoch=epoch,step=step,loss=float(loss.detach()),source_indices=ids)
                if time.monotonic()>=next_checkpoint:
                    rec.event('checkpoint_start',step=step)
                    torch.save({'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),'step':step},rec.root/f'checkpoint_{step}.pt')
                    rec.event('checkpoint_end',step=step);next_checkpoint+=self.spec['checkpoint_sec']
            rec.event('epoch',epoch=epoch,complete=finished)
        torch.save(self.model.state_dict(),rec.root/'final_model.pt')
        if self.kind=='forecast':
            self.model.eval()
            for split,indices in [('validation',self.validation_indices),('test',self.test_indices)]:
                outputs=[]; targets=[]
                with torch.inference_mode():
                    for offset in range(0,len(indices),self.batch):
                        ids=indices[offset:offset+self.batch]
                        x=torch.stack([self.values[i-168:i] for i in ids]).cuda()
                        outputs.append(self.model(x).cpu().numpy()*self.std+self.mean)
                        targets.append(self.np.stack([self.values[i:i+24].numpy() for i in ids])*self.std+self.mean)
                self.np.savez_compressed(rec.root/f'{split}_predictions.npz',predictions=self.np.concatenate(outputs),
                    targets=self.np.concatenate(targets),indices=indices,mean=self.mean,std=self.std)
        rec.event('training_finished',steps=step,window_remaining_s=max(0,deadline-time.monotonic()))
        # Completing 20 epochs does not truncate the requested measurement window.
        if not self.spec.get('preparation'):
            time.sleep(max(0,deadline-time.monotonic()))


def prepare_task(spec, root, lock):
    if spec['kind']=='llm': return LLM(spec,root,lock)
    if spec['kind']=='idle': return None
    return TorchTask(spec,root,lock)
