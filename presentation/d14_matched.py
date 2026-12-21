"""Frozen Agent 4 comparison using the actual Agent 3 episode loop and reference receipts."""
import csv, json, time, sys, os, io, subprocess, pickle, traceback, random, shutil, gzip
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from presentation.d14_policy import ROOT,OUT,SHA,load_candidate,file_sha,read
from scripts.agent3_final_eval import SCHEDULE
from scripts.phase3_eval import episode
from mc_rl.tasks import get_task
from mc_rl.macros import MACRO_INDEX

BASE=ROOT/'runs/bc/agent3_final'
DEST=OUT/'matched40'
CASES=SCHEDULE[:10]
UPDATES=(40,80,120,160)
def say(*parts):
    print(time.strftime('%H:%M:%S'),*parts,flush=True)

def write(path,content):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(content,encoding='utf8')
    for n in range(20):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if n==19:raise
            time.sleep(.1)

def save(path,obj):
    write(path,json.dumps(obj,indent=2,ensure_ascii=False,default=float))

def preflight():
    ref={}
    with (BASE/'comparison.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['arm']=='candidate' and r['group']=='core':
                name,seed=r['task'],int(r['seed'])
                path=BASE/'eval/agent3'/f'{name}_{seed}'/'result.json'
                v=read(path)
                assert file_sha(path)==r['result_sha256'] and float(r['score'])==v['score']
                assert (v['task'],v['seed'],v['horizon'],v['repeat'])==(name,seed,get_task(name).horizon,8)
                ref[name]=v
    assert [(t,v['seed']) for t,v in ref.items()]==CASES and len(CASES)==10
    assert sum(v['score'] for v in ref.values())==575
    manifest=read(BASE/'manifest.json')
    for f,sha in manifest['dependencies_and_evidence'].items():
        assert file_sha(ROOT/f)==sha,f
    assert file_sha(BASE/'bc.pt')==SHA
    weights={}
    for u in UPDATES:
        source=OUT/'main'/f'candidate_{u:04d}.pt'
        cp=torch.load(source,map_location='cpu',weights_only=True)
        assert cp['updates']==u and cp['init_sha256']==SHA
        a=load_candidate(source)
        assert a.actor is not None and not a.actor.training and not a.temporal.training
        assert all(torch.isfinite(v).all() for v in a.actor.state_dict().values())
        weights[u]=file_sha(source)
    assert len(set(weights.values()))==4
    say('CHECK_OK controller=unchanged weights=4 cases=10 baseline=575 repeat=8')
    return ref,weights

class Game:
    action_repeat=8
    def __init__(self,seed,folder,tag):
        self.tag=tag
        self.log=(folder/'game.log').open('ab')
        self.proc=subprocess.Popen(['wsl.exe','-d','Ubuntu','--cd',str(ROOT),'--',
            '/opt/minecraft-agent4/env38/bin/python','-B','-u','presentation/d14_test_game.py',str(seed)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        self.action_space=self
        self.n=0
    def no_op(self):
        return self.noop.copy()
    def reset(self):
        raw,self.noop=pickle.load(self.proc.stdout)
        assert raw['pov'].shape==(64,64,3)
        say('RESET_OK',self.tag,'pov=64x64')
        return raw
    def send(self,msg):
        pickle.dump(msg,self.proc.stdin,protocol=4)
        self.proc.stdin.flush()
    def step(self,act):
        self.send({k:v.tolist() if isinstance(v,(np.ndarray,np.generic)) else v for k,v in act.items()})
        raw,done,t,alive=pickle.load(self.proc.stdout)
        self.n+=1
        if self.n==1 or self.n%100==0:
            say('PROGRESS',self.tag,'ticks='+str(t),'alive='+str(alive))
        return raw,0.,done,dict(survival_steps=t,alive=alive)
    def close(self):
        try:self.send(None)
        except OSError:pass
        try:self.proc.wait(timeout=35)
        except subprocess.TimeoutExpired:self.proc.terminate()
        self.log.close()

class Bridge:
    def __init__(self,folder,tag):
        self.folder,self.tag=folder,tag
    def factory(self,seed,action_repeat,strip_reward,resolution):
        assert (action_repeat,strip_reward,resolution)==(8,True,(64,64))
        return Game(seed,self.folder,self.tag)
    def split(self,raw,*args):return raw
    def close_macro(self,*args):pass

def summary(ref,results):
    out=io.StringIO()
    writer=csv.writer(out)
    writer.writerow(['task','seed','Agent3']+[f'u{u}' for u in UPDATES]+[f'delta_{u}' for u in UPDATES])
    lines=['# 十个开发世界的冻结评测','',f'已完成 {len(results)}/40 局。每个专项固定一个世界。空白表示待测。','',
           'Agent 3 使用原版确定性推理的已有回执。DAPG 保留相同的 Controller，在允许的移动动作上采样。四个检查点在同一任务上共用动作随机种子。分差包含采样方式差异，不能单独归因于参数更新。','',
           '|任务|世界|Agent 3|更新 40|更新 80|更新 120|更新 160|','|---|---:|---:|---:|---:|---:|---:|']
    for name,seed in CASES:
        base=int(ref[name]['score'])
        scores=[int(results[u,name]['score']) if (u,name) in results else '' for u in UPDATES]
        row=[name,seed,base]+scores
        writer.writerow(row+[x-base if x!='' else '' for x in scores])
        lines.append('|'+'|'.join(map(str,row))+'|')
    for k,label in [('score','总分'),('success','成功项数')]:
        base=sum(int(r[k]) for r in ref.values())
        totals=[sum(int(results[u,t][k]) for t,_ in CASES) if all((u,t) in results for t,_ in CASES) else '' for u in UPDATES]
        row=[label,'',base]+totals
        writer.writerow(row+[x-base if x!='' else '' for x in totals])
        lines.append('|'+'|'.join(map(str,row))+'|')
    write(DEST/'comparison.csv','\ufeff'+out.getvalue())
    write(DEST/'comparison.md','\n'.join(lines)+'\n')
    save(DEST/'status.json',dict(completed=len(results),total=40,decisions=sum(x['decisions'] for x in results.values()),
        ticks=sum(x['ticks'] for x in results.values()),training_updates=0,results=list(results.values())))

@torch.no_grad()
def main():
    import msvcrt
    torch.set_num_threads(2)
    ref,weights=preflight()
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='run'
    DEST.mkdir(exist_ok=True)
    with (DEST/'eval.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        save(DEST/'protocol.json',dict(schedule=CASES,weights=weights,repeat=8,agent3='historical deterministic',
             controller=file_sha(ROOT/'mc_rl/agent3_final.py'),evaluation=file_sha(ROOT/'scripts/phase3_eval.py'),
             dapg='sample_moves=True',action_seed='44014 + task index (0 based)',train=False))
        results={}
        for i,(name,seed) in enumerate(CASES):
            for u in UPDATES:
                arm=f'u{u:04d}'
                dest=DEST/arm
                dest.mkdir(exist_ok=True)
                path=dest/'bc.pt'
                if not path.exists():shutil.copyfile(OUT/'main'/f'candidate_{u:04d}.pt',path)
                assert file_sha(path)==weights[u]
                tag=f'case={len(results)+1}/40 update={u} task={name} seed={seed} horizon={get_task(name).horizon}'
                key=f'{name}_{seed}'
                receipt=dest/(key+'.json')
                if receipt.exists():
                    row=read(receipt)
                    assert row['weights']==weights[u] and row['seed']==seed
                else:
                    if (DEST/'STOP').exists():say('STOPPED',tag);return
                    for attempt in range(1,4):
                        run=arm+f'_try{attempt}'
                        folder=dest/'eval'/run/key
                        if (folder/'launch.json').exists() and not (folder/'result.json').exists():continue
                        folder.mkdir(parents=True,exist_ok=True)
                        say('START',tag,'attempt='+str(attempt))
                        agent=load_candidate(path,name)
                        agent.actor.requires_grad_(False).eval()
                        torch.manual_seed(44014+i)
                        random.seed(44014+i)
                        np.random.seed(44014+i)
                        try:
                            row=episode(run,name,seed,dest=dest,factory=lambda _:agent,
                                        diagnostics=Bridge(folder,tag))
                        except (EOFError,ConnectionError,OSError,pickle.UnpicklingError):
                            (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
                            say('ENV_ERROR',tag,'see',folder)
                            time.sleep(8)
                            continue
                        assert row['weights']==weights[u] and row['illegal']==0
                        assert row['repeat']==8 and row['seed']==seed and row['horizon']==get_task(name).horizon
                        with gzip.open(folder/'macros.jsonl.gz','rt',encoding='utf8') as f:
                            trace=[json.loads(line) for line in f]
                        assert len(trace)==row['decisions'] and trace[-1]['score']==row['score']
                        row.update(update=u,baseline=ref[name]['score'],delta=row['score']-ref[name]['score'],
                                   sampled=sum(x['source']=='sampled' for x in trace),attempt=attempt)
                        save(receipt,row)
                        break
                    else:raise RuntimeError('No valid evaluation for '+tag)
                results[u,name]=row
                summary(ref,results)
                say('RESULT',tag,'score=%g agent3=%g delta=%+g success=%s sampled=%d'%(
                    row['score'],row['baseline'],row['delta'],row['success'],row['sampled']))
        for u in UPDATES:
            total=sum(results[u,t]['score'] for t,_ in CASES)
            say('TOTAL update=%d score=%g/1000 agent3=575 delta=%+g'%(u,total,total-575))
        say('FINISHED 40/40',DEST/'comparison.md')

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc(file=sys.stdout)
        raise
