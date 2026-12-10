"""Single-instance recording supervisor. Real startup requires explicit owner registration."""
import argparse,json,os,signal,subprocess,sys,time,uuid
from pathlib import Path
from .record import ROOT,H,OUT,digest
from .live_io import write_json,append,finalize

MODULE='evidence.agent2.phase0_v2_supplement.runtime'
SOURCES=['controller.py','live_io.py','runtime.py','record.py']
OFFICIAL=['mc_rl/expert.py','mc_rl/task_env.py','mc_rl/macros.py','mc_rl/features.py',
          'mc_rl/privileged.py','mc_rl/tasks.py','survive_day/survive_specs.py','survive_day/wrappers.py','survive_day/constants.py']
def source_hashes():
    paths=[H/p for p in SOURCES]+[ROOT/p for p in OFFICIAL]+[OUT/'collection_plan.jsonl',H/'world_registry.json']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def limits_ok(limits):
    maxima=dict(reset_attempts=24,teacher_macro_decisions=48000,wall_seconds=28800,concurrency=1)
    if not isinstance(limits,dict) or set(limits)!=set(maxima):raise ValueError('budget requires four explicit limits')
    if any(type(limits[k]) is not int or not 0<limits[k]<=v for k,v in maxima.items()):
        raise ValueError('invalid or above-proposal registered budget')

def authorize():
    r=json.loads((H/'registration.json').read_text(encoding='utf8'))
    if r.get('status')!='confirmed' or not r.get('confirmed_by') or not r.get('confirmation_reference'):
        raise RuntimeError('REAL_START_BLOCKED: owner entrypoint and actual budget not registered')
    if r.get('entrypoint')!=MODULE or r.get('source_hashes')!=source_hashes():
        raise RuntimeError('REAL_START_BLOCKED: approved entrypoint/code/plan hashes mismatch')
    if r.get('unpublished_world_reservations_checked') is not True:
        raise RuntimeError('REAL_START_BLOCKED: outstanding reserved-world audit')
    limits_ok(r.get('actual_limits'))
    if sys.platform!='linux':raise RuntimeError('real recording requires existing Linux/WSL2 runtime')
    from importlib.metadata import version
    if version('minerl')!='0.4.4':raise RuntimeError('expected existing MineRL 0.4.4')
    return r

class Lock:
    def __init__(self,path):self.path=path;self.token=uuid.uuid4().hex
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd=os.open(str(self.path),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w',encoding='utf8') as f:
            json.dump(dict(pid=os.getpid(),token=self.token),f);f.flush();os.fsync(f.fileno())
        return self
    def __exit__(self,*args):
        if self.path.exists() and json.loads(self.path.read_text())['token']==self.token:self.path.unlink()

def read(path):return json.loads(path.read_text(encoding='utf8'))
def remaining(ledger,now=None):
    now=time.time() if now is None else now
    elapsed=now-ledger['started']
    if elapsed<0:raise RuntimeError('clock moved backwards')
    return ledger['limits']['wall_seconds']-elapsed

def plan_for(seed):
    plans=[json.loads(s) for s in (OUT/'collection_plan.jsonl').read_text(encoding='utf8').splitlines()]
    chosen=[p for p in plans if p['seed']==seed]
    if len(chosen)!=1 or str(seed) in read(H/'world_registry.json')['reserved']:raise ValueError('seed not uniquely allocated or reserved')
    p=chosen[0]
    if p['world_id']!='minerl:'+str(seed) or p['split'] not in ('train','validation'):raise ValueError('invalid fixed world side')
    return p

def reserve_macro(ledger_path,attempt_id,per_run):
    ledger=read(ledger_path);a=ledger['attempts'][attempt_id]
    if remaining(ledger)<=0:raise TimeoutError('global wall budget')
    if time.time()>=a['deadline']:raise TimeoutError('attempt wall budget')
    if ledger['reserved_macros']>=ledger['limits']['teacher_macro_decisions'] or a['reserved_macros']>=per_run:
        return False
    ledger['reserved_macros']+=1;a['reserved_macros']+=1
    write_json(ledger_path,ledger);return True

def worker(request_path):
    r=read(request_path);kind=r['kind'];folder=Path(r['folder']);ledger_path=Path(r['ledger'])
    if kind not in ('mock','minerl'):raise ValueError('kind')
    if r['supervisor_pid']!=os.getppid():raise RuntimeError('worker must be launched by its supervisor')
    lock=read(Path(r['lock']))
    if lock['pid']!=r['supervisor_pid'] or lock['token']!=r['lock_token']:raise RuntimeError('supervisor lock mismatch')
    if kind=='minerl':authorize()
    ledger=read(ledger_path)
    if ledger['attempts'][r['attempt_id']]['status']!='reset_reserved':raise RuntimeError('reset not precharged')
    if remaining(ledger)<=0 or time.time()>=r['deadline']:raise TimeoutError('budget before factory')
    from .controller import SupplementTeacher
    from .live_io import Capture
    from mc_rl.macros import MACROS
    teacher=SupplementTeacher(r['seed']);env=None;status='error';error=None
    try:
        if kind=='mock' and r.get('simulate')=='reset_error':raise RuntimeError('injected reset failure')
        if kind=='mock' and r.get('simulate')=='hang_reset':time.sleep(120)
        env=Capture(kind,folder,teacher)
        obs=env.reset(r['task'],r['seed']);env.persist_boundary(obs)
        if kind=='minerl' and any(float(v)!=0 for v in env.trace[0]['standard']['inventory'].values()):
            raise ValueError('nonempty natural starting inventory')
        status='macro_limit'
        for i in range(r['macro_limit']):
            if not reserve_macro(ledger_path,r['attempt_id'],r['macro_limit']):break
            action=teacher.act(env.state,env.priv,env.mem,env.tracker)
            label=MACROS.index(action)
            if not obs['mask'][label]:raise ValueError('teacher selected masked action: '+action)
            intent=dict(teacher.intent)
            if kind=='mock':intent['eligibility']='diagnostic'
            row=dict(intent,step=i,action=label,macro=action,tick_before=env.mem.ticks,
                     evidence_frames=[i],controller_events=teacher.outcomes,
                     food_le5=env.state['food']<=5,food_available=env.state['meat']>0)
            append(folder/'dispatch.jsonl',row)
            if kind=='mock' and r.get('simulate')=='step_error':raise RuntimeError('injected step failure')
            obs,_,done,info=env.step(label);env.persist_boundary(obs)
            if done:status='episode_end';break
    except BaseException as e:
        error=repr(e);status='error'
    finally:
        # Supervisor remains able to terminate close() if the environment wedges.
        write_json(folder/'worker_result.json',dict(status=status,error=error))
        if env is not None:env.close()
    return 0 if error is None else 1

def terminate_owned(proc):
    if sys.platform=='linux':
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    else:proc.kill()  # Windows is mock-only; real gate requires Linux.
    proc.wait(timeout=10)

def supervise(kind,seed,mock_name=None,simulate=None,wall=30,macros=8):
    if kind not in ('mock','minerl'):raise ValueError('kind')
    r=authorize() if kind=='minerl' else None  # must precede folder creation or factory use
    p=plan_for(seed)
    if kind=='minerl':
        if simulate:raise ValueError('failure injection is mock-only')
        folder_root=OUT/'raw';ledger_root=H/'live_accounting';limits=r['actual_limits']
    else:
        if not mock_name or not mock_name.replace('_','').isalnum():raise ValueError('unique mock name required')
        if not 1<=macros<=32 or not 1<=wall<=120:raise ValueError('diagnostic cap')
        folder_root=ledger_root=H/'runtime_mock'/mock_name
        limits=dict(reset_attempts=2,teacher_macro_decisions=macros,wall_seconds=wall,concurrency=1)
    ledger_root.mkdir(parents=True,exist_ok=True)
    with Lock(ledger_root/'active.lock') as lock:
        ledger_path=ledger_root/'ledger.json'
        ledger=read(ledger_path) if ledger_path.exists() else dict(started=time.time(),limits=limits,
            registration_sha256=digest(H/'registration.json') if kind=='minerl' else None,
            source_hashes=source_hashes(),reserved_macros=0,attempts={})
        if ledger['limits']!=limits or ledger['source_hashes']!=source_hashes():raise RuntimeError('ledger budget/source version changed')
        if kind=='minerl' and ledger['registration_sha256']!=digest(H/'registration.json'):raise RuntimeError('registration changed mid-ledger')
        if len(ledger['attempts'])>=limits['reset_attempts'] or remaining(ledger)<=0:raise RuntimeError('reset or wall cap')
        if ledger['reserved_macros']>=limits['teacher_macro_decisions']:raise RuntimeError('macro cap before reset')
        previous=[a for a in ledger['attempts'].values() if a['seed']==seed]
        if any(a['split']!=p['split'] for a in previous):raise RuntimeError('world switched side')
        attempt_id='%03d_%d'%(len(ledger['attempts'])+1,seed)
        folder=folder_root/attempt_id
        if folder.exists():raise RuntimeError('refuse evidence overwrite')
        deadline=min(ledger['started']+limits['wall_seconds'],time.time()+p['budget']['proposed_wall_seconds'])
        row=dict(seed=seed,world_id=p['world_id'],task=p['task'],split=p['split'],kind=kind,
            status='reset_reserved',started=time.time(),deadline=deadline,reserved_macros=0,
            folder=folder.relative_to(ROOT).as_posix())
        ledger['attempts'][attempt_id]=row
        write_json(ledger_path,ledger)  # failed process startup also consumes this reset reservation
        folder.mkdir(parents=True)
        # Freeze exact sources with every attempt, including failures and mocks.
        for rel,sha in source_hashes().items():
            target=folder/'source_snapshot'/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/rel).read_bytes())
            if digest(target)!=sha:raise RuntimeError('source changed during reservation')
        request=dict(row,folder=str(folder),ledger=str(ledger_path),attempt_id=attempt_id,
            lock=str(lock.path),lock_token=lock.token,supervisor_pid=os.getpid(),
            macro_limit=min(p['budget']['proposed_macro_decisions'],limits['teacher_macro_decisions']-ledger['reserved_macros']),
            simulate=simulate)
        request_path=folder/'request.json';write_json(request_path,request)
        proc=None;failure=None
        try:
            with (folder/'worker.log').open('wb') as log:
                proc=subprocess.Popen([sys.executable,'-B','-m',MODULE,'--worker',str(request_path)],
                    cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,start_new_session=sys.platform=='linux')
                # A monotonic timeout also covers hung constructors, reset, step and close.
                timeout=max(0.001,deadline-time.time())
                try:proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    failure='wall_timeout';terminate_owned(proc)
        except BaseException as e:
            failure=repr(e)
            if proc is not None and proc.poll() is None:terminate_owned(proc)
        result=read(folder/'worker_result.json') if (folder/'worker_result.json').exists() else {}
        metadata=dict(seed=seed,world_id=p['world_id'],task=p['task'],split=p['split'] if kind=='minerl' else 'diagnostic',
            kind=kind,action_repeat=8,official_commit='3add573f62ec1aad576012ef38c02cc73bac0edb',
            teacher='SupplementTeacher',source_hashes=source_hashes(),
            recording_stop=failure or result.get('status','worker_failed'),error=failure or result.get('error'))
        n,pending=finalize(folder,metadata)
        ledger=read(ledger_path);a=ledger['attempts'][attempt_id]
        trace=read(folder/'trace.json')['trace']
        a.update(observed_ticks=trace[-1]['ticks'] if trace else 0,
                 ended=time.time(),status=metadata['recording_stop'],error=metadata['error'],
                 completed_macros=n,pending_dispatch=pending,worker_exit=None if proc is None else proc.returncode)
        write_json(ledger_path,ledger)
        if kind=='minerl':
            append(H/'attempts.jsonl',a)
            write_json(H/'budget.json',dict(real_reset_attempts=len(ledger['attempts']),
                teacher_macro_decisions=ledger['reserved_macros'],
                real_ticks=sum(x.get('observed_ticks',0) for x in ledger['attempts'].values()),
                collection_wall_seconds=time.time()-ledger['started'],student_decisions=0,parameter_updates=0,
                paid_spend=0,actual_limits=limits,stop_reason=a['status'],authoritative_ledger=str(ledger_path)))
        print(json.dumps(a,ensure_ascii=False),flush=True)
        return a

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['mock','minerl']);p.add_argument('--seed',type=int,default=720100)
    p.add_argument('--mock-name');p.add_argument('--macros',type=int,default=8);p.add_argument('--wall',type=int,default=30)
    p.add_argument('--simulate',choices=['reset_error','step_error','hang_reset']);p.add_argument('--worker',type=Path)
    a=p.parse_args()
    if a.worker:raise SystemExit(worker(a.worker))
    if not a.kind:p.error('--kind required')
    supervise(a.kind,a.seed,a.mock_name,a.simulate,a.wall,a.macros)
if __name__=='__main__':main()
