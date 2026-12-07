"""Paired Azure prompt-optimizer trial. See the accompanying report for scope."""
import argparse
import asyncio
import hashlib
import itertools
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'rsi-v1'), str(ROOT / 'gepa/src')]
from gepa import EvaluationBatch, optimize
from rsi.model import AzureModel, MODEL

BASE = {
    'facts': 'Compare each summary with the source article and identify its material factual discrepancies.',
    'decision': 'Which summary is more factually consistent with the source article? Choose the more faithful summary or T when equally consistent.',
}
POLICY = 'Evaluate only factual consistency against the source. Ignore coverage and style except where they change what is claimed. Treat each article independently.'
RSI = 'Diagnose the example independently, repair its faulty stage and preserve existing correct behavior. Candidate repairs on distinct stages may be composed and retested.'
LABELS = ['L', 'R', 'T']
TEXT = {'type': 'string'}
def obj(fields):
    return {'type':'object', 'properties':fields, 'required':list(fields), 'additionalProperties':False}
def enums(values):
    return {'type':'string', 'enum':values}
def read(path):
    return json.loads(path.read_text())
def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    temp.replace(path)
def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
def groups(rows):
    return [rows[i:i+3] for i in range(0,len(rows),3)]
def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n')

class Trial:
    def __init__(self, args):
        self.out = args.work
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = self.out/'cache'
        self.cache.mkdir(exist_ok=True)
        source = args.data
        exclude = set(read(source/'filtered.json'))
        self.dev = [x for x in read(source/'dev.json') if x['id'] not in exclude]
        self.test = [x for x in read(source/'test.json') if x['id'] not in exclude]
        assert (len(self.dev), len(self.test)) == (11,15)
        assert len({x['id'] for x in self.dev+self.test}) == 26
        self.memory = read(args.memory)
        paper = read(ROOT/'combined-rsi/methods.json')
        self.guides = {entry.splitlines()[0][2:]:entry.split('\n\n')[1] for entries in paper.values() for entry in entries}
        assert len(self.guides)==11
        self.guides.update({'RSI v1':RSI, 'Combined RSI':'Apply these five layers in order. '+' '.join(self.guides.values())})
        self.uses = defaultdict(set)
        self.pending = {}
        self.events = self.out/'attempts.jsonl'
        spent = len(self.events.read_text().splitlines()) if self.events.exists() else 0
        self.az = AzureModel(env_file=ROOT/'.env', concurrency=12, max_calls=max(0,1800-spent), on_attempt=lambda role:append(self.events, {'role':role,'time':time.time()}))
    async def ask(self, rep, arm, phase, role, instructions, payload, schema, limit):
        body = {'model':MODEL, 'store':False, 'reasoning':{'effort':'low'}, 'instructions':instructions,
                'input':'Return one JSON object.\n'+json.dumps(payload, ensure_ascii=False),
                'text':{'format':{'type':'json_schema','name':'response','schema':schema,'strict':True}}, 'max_output_tokens':limit}
        key = signature([rep, role, body])
        path = self.cache/(key+'.json')
        self.uses[rep,arm,phase].add(key)
        async def fetch():
            start = time.monotonic()
            try:
                res = await self.az.request(role, body)
            except (ValueError, RuntimeError) as exc:
                # Record content refusals without resubmitting or altering the request.
                if 'content_filter' not in str(exc) and 'did not return role content' not in str(exc):
                    raise
                row={'error':'provider_block', 'seconds':time.monotonic()-start,'role':role}
            else:
                row={'value':dict(res), **res.usage, 'seconds':time.monotonic()-start,'role':role}
            write(path,row)
            return row
        if path.exists():
            row=read(path)
        else:
            if key not in self.pending:
                self.pending[key]=asyncio.create_task(fetch())
            row=await self.pending[key]
        return row.get('value')
    async def score(self, rep, arm, phase, plan, rows):
        async def batch(items):
            data={'s'+str(i):c['input'] for i,c in enumerate(items)}
            fmt=obj({k:obj({'L':TEXT,'R':TEXT}) for k in data})
            facts=await self.ask(rep,arm,phase,'facts',POLICY+' '+plan['facts']+' For each side give at most 22 words of evidence.',data,fmt,1800)
            if facts is None:
                return {c['id']:{'winner':None,'facts':None} for c in items}
            payload={k:{'input':v,'facts':facts[k]} for k,v in data.items()}
            scores=await self.ask(rep,arm,phase,'decision',POLICY+' '+plan['decision'],payload,obj({k:enums(LABELS) for k in data}),1200)
            return {c['id']:{'winner':scores[k] if scores else None,'facts':facts[k]} for k,c in zip(data,items)}
        results=await asyncio.gather(*(batch(g) for g in groups(rows)))
        return {k:v for b in results for k,v in b.items()}
    def correct(self, preds):
        return {x['id'] for x in self.dev if preds[x['id']]['winner']==x['expected']}
    def trace(self, row, preds):
        return {'summaries':{k:row['input'][k] for k in ('L','R')},'facts':preds[row['id']]['facts'],
                'predicted':preds[row['id']]['winner'],'dev_reference':row['expected']}
    async def train(self, rep, arm):
        before=await self.score(rep,arm,'dev',BASE,self.dev)
        hits=self.correct(before)
        if any(x['winner'] is None for x in before.values()):
            raise RuntimeError('Baseline provider block, review coverage')
        rec={'base_dev':len(hits),'candidates':[], 'changed':False}
        if arm=='Baseline':
            return BASE,rec
        if arm=='GEPA':
            return await self.native(rep,arm,before,rec)
        # Common development evidence, prioritized errors with different reference labels.
        priority=sorted(self.dev,key=lambda c:(c['id'] in hits, c['id']))
        targets=[priority[0],next((c for c in priority[1:] if c['id'] not in hits and c['expected']!=priority[0]['expected']),priority[1])]
        control=next((c for c in priority if c['id'] in hits and c not in targets),priority[-1])
        async def propose(target):
            evidence=[self.trace(c,before) for c in [target,control]]
            reply=await self.ask(rep,arm,'dev','repair',
                'Use the method guide to diagnose the first development example and propose a general repair for one stage. Use the second example to check preservation. Return a 15-60 word complete replacement instruction without article-specific details or a default side. Also give a short reason.',
                {'method':arm,'guide':self.guides[arm], 'initial':BASE,'task':POLICY,'memory':self.memory,'traces':evidence},
                obj({'stage':enums(list(BASE)),'instruction':TEXT,'reason':TEXT}),1400)
            return {**BASE,reply['stage']:reply['instruction']} if reply and reply['instruction'].strip() else None
        candidates=await asyncio.gather(*(propose(c) for c in targets))
        rec['proposals_returned']=sum(p is not None for p in candidates)
        scored={}
        async def assess(p):
            pred=await self.score(rep,arm,'dev',p,self.dev)
            correct=self.correct(pred)
            return p,correct,all(x['winner'] is not None for x in pred.values())
        for p,correct,complete in await asyncio.gather(*(assess(p) for p in candidates if p)):
            scored[signature(p)]=(p,correct,complete)
        if arm in ('RSI v1','Combined RSI') and all(candidates):
            a,b=candidates
            edits=[{k:v for k,v in p.items() if v!=BASE[k]} for p in (a,b)]
            if (not (edits[0].keys() & edits[1].keys())
                and all(scored[signature(p)][2] and c['id'] in scored[signature(p)][1]-hits for c,p in zip(targets,candidates))):
                merged={**BASE,**edits[0],**edits[1]}
                scored[signature(merged)]=await assess(merged)
        best=BASE
        best_score=len(hits)
        for key,(p,correct,complete) in scored.items():
            rec['candidates'].append({'key':key,'correct':len(correct),'losses':len(hits-correct),'complete':complete})
            if complete and hits<=correct and len(correct)>best_score:
                best,best_score=p,len(correct)
        rec.update(changed=best!=BASE,selected_dev=best_score)
        return best,rec
    async def native(self,rep,arm,before,rec):
        loop=asyncio.get_running_loop()
        trial=self
        full={}
        reflections=[]
        def sync(coro):
            return asyncio.run_coroutine_threadsafe(coro,loop).result()
        class Adapter:
            propose_new_texts=None
            def evaluate(self,batch,candidate,capture_traces=False):
                key=signature(candidate)
                if key not in full:
                    full[key]=sync(trial.score(rep,arm,'dev',candidate,trial.dev))
                pred=full[key]
                scores=[float(pred[x['id']]['winner']==x['expected']) for x in batch]
                return EvaluationBatch(outputs=[pred[x['id']]['winner'] for x in batch],scores=scores,
                    trajectories=[trial.trace(x,pred) for x in batch] if capture_traces else None)
            def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
                return {k:[{'task':POLICY,'memory':trial.memory,'feedback':trace} for trace in eval_batch.trajectories] for k in components_to_update}
        def reflect(prompt):
            result=sync(trial.ask(rep,arm,'dev','gepa_reflection','Follow the supplied GEPA task. Return the replacement instruction in text. Use 15-60 English words without article-specific details.',prompt,obj({'text':TEXT}),1400))
            reflections.append(bool(result))
            return result['text'] if result else ''
        def stop(state):
            return len(reflections)>=2 or max(state.program_full_scores_val_set)>=1 or state.i>=8
        def run():
            return optimize(seed_candidate=dict(BASE), trainset=trial.dev,valset=trial.dev,adapter=Adapter(),
                reflection_lm=reflect,stop_callbacks=stop,reflection_minibatch_size=3,cache_evaluation=True,
                seed=100+rep,raise_on_exception=True,display_progress_bar=False)
        result=await asyncio.to_thread(run)
        best=result.best_candidate
        if any(x['winner'] is None for x in full[signature(best)].values()):
            best=BASE
        rec.update(changed=best!=BASE,selected_dev=len(self.correct(full[signature(best)])),
                   proposals_returned=sum(reflections),evaluated=len(full))
        return best,rec

    async def run(self):
        arms=['Baseline','RSI v1','Combined RSI',*list(self.guides)[:-2]]
        keys=list(itertools.product(range(1,4),arms))
        async def train_one(rep,arm):
            plan,stats=await self.train(rep,arm)
            return {'rep':rep,'arm':arm,'plan':plan,'training':stats}
        locked=await asyncio.gather(*(train_one(*k) for k in keys))
        write(self.out/'locked.json',locked)
        print('Locked 42 plans',flush=True)
        async def evaluate(row):
            rep,arm=row['rep'],row['arm']
            pred=await self.score(rep,arm,'test',row['plan'],self.test)
            guesses={k:v['winner'] for k,v in pred.items()}
            usage={}
            for phase in ('dev','test'):
                used=[read(self.cache/(k+'.json')) for k in self.uses[rep,arm,phase]]
                usage[phase]={'requests':len(used),'tokens':sum(x.get('input_tokens',0)+x.get('output_tokens',0) for x in used),
                              'service_seconds':round(sum(x['seconds'] for x in used),2),'blocks':sum('error' in x for x in used)}
            return {**row,'predictions':guesses,'usage':usage}
        final=await asyncio.gather(*(evaluate(row) for row in locked))
        write(self.out/'runs.json',final)
        write(self.out/'references.json',[{k:c[k] for k in ('id','stratum','expected')} for c in self.test])
        print('Completed',len(final),'runs',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('work','data','memory'):
        parser.add_argument('--'+name,required=True,type=Path)
    asyncio.run(Trial(parser.parse_args()).run())
