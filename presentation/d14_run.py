"""Single-flight real DAPG training. Run as python -m presentation.d14_run main."""
import json, os, time, pickle, subprocess, sys, traceback
from copy import deepcopy
from types import SimpleNamespace
from collections import Counter,deque
from pathlib import Path
import numpy as np
import torch
from mc_rl.features import snapshot,vectorize,_scalar
from mc_rl.tasks import TaskTracker, get_task, classify_death, TASK_INDEX
from mc_rl.skill_agent import SkillAgent
from mc_rl.macros import MACRO_INDEX
from mc_rl.privileged import extract
from mc_rl.phase2_dagger.teacher import TeacherSidecar
from presentation.d14_signals import verified,score_transition
from mc_rl.phase2_dagger.constants import TRAIN_CONDITIONS
from presentation.d14_policy import (CFG,Learner,ROOT,OUT,SHA,read as read_json,file_sha,
                                     load_agent,load_candidate,history)
from mc_rl.tasks import TASK_NAMES,SUNSET_TICK
from mc_rl.macros import MACROS
from mc_rl.agent3_final import Final
UP=read_json(ROOT/'runs/bc/agent3_final/budget.json')['inherited']
assert UP==dict(decisions=13531,episodes=13)
PRIOR=[UP['decisions'],UP['episodes']]
LIMITS={'main':(100000-PRIOR[0],100-PRIOR[1]),'smoke':(64,1)}
STANDARD=('life_stats','location_stats','inventory','equipped_items','pov')
CYCLE=('wood','craft','tools','hunt','eat','torch','shelter','explore','wood','craft','tools','nightfall','survive_day')
assert set(CYCLE)==set(TASK_NAMES)
HORIZONS={'wood':(8000,6000,4000,2400),'craft':(8000,6000,4800,3600),
          'tools':(10000,8000,7000,6000)}
assert all(get_task(k).horizon==v[-1] for k,v in HORIZONS.items())

def curriculum_for(name,episodes):
    # Count only completed worlds at the current limit. Reconstruct on resume.
    limits=HORIZONS.get(name,(get_task(name).horizon,))
    stage=0
    results=[]
    for row in episodes:
        if stage==len(limits)-1:break
        if row['task']!=name or not row['completed']:continue
        assert row['train_horizon']==limits[stage]
        results.append(row['next_limit_success'])
        if (len(results)>=3 and sum(results[-3:])>=2):
            stage+=1
            results=[]
    return stage+1,limits[stage],limits[min(stage+1,len(limits)-1)]

def training_alive(public, env_alive=True):
    """A terminal health reading can precede MineRL's is_alive flag."""
    stats=public.get('life_stats') or {}
    return bool(env_alive and _scalar(stats.get('is_alive'),1.) and _scalar(stats.get('life'),20.)>0.)

def cutoff_summary(tracker,pending,public,tick):
    # End a copy at the exact cutoff, even in the middle of a long macro.
    shadow=deepcopy(tracker)
    shadow.mem.ticks=tick
    state=snapshot(public,shadow.mem)
    state['alive']=float(training_alive(public))
    shadow.update(state,pending['action'],tick-pending['tick'],final=True)
    return dict(score=shadow.score,success=shadow.success,milestones=dict(shadow.done))

def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())
def publish(tmp,p):
    # Windows readers can briefly block replacement. Never send another action before the write succeeds.
    for attempt in range(25):
        try:
            os.replace(tmp,p)
            return
        except PermissionError:
            if attempt==24:raise
            time.sleep(min(.25,.02*(attempt+1)))
def write(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(dump(x),encoding='utf8')
    publish(tmp,p)
def append(p,x):
    with p.open('a',encoding='utf8') as f:f.write(dump(x)+'\n')
def save(p,x):
    tmp=p.with_suffix('.tmp')
    torch.save(x,tmp)
    publish(tmp,p)
def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x] if p.exists() else []
def announce(text):
    print(time.strftime('%H:%M:%S'),text,flush=True)

class Budget:
    """Charge a world before reset and a macro before sending. No concurrent pending actions."""
    def __init__(self,folder,phase,prior,limits=None):
        self.p=folder/'budget.json'
        self.prior=prior
        self.steps,self.worlds=limits or LIMITS[phase]
        if self.p.exists():
            b=read_json(self.p)
            assert b['prior']==prior and b['init']==SHA and b['phase']==phase
            assert b['limits']==[self.steps,self.worlds]
            self.d,self.e=b['decision_steps'],b['episodes_charged']
        else:self.d,self.e=0,0
        self.phase=phase
        self.active=False
        self.reason='ready'
        self.flush()
    def flush(self):
        d,e=self.d+self.prior[0],self.e+self.prior[1]
        write(self.p,dict(phase=self.phase,init=SHA,prior=self.prior,limits=[self.steps,self.worlds],
            decision_steps=self.d,episodes_charged=self.e,joint_steps=d,joint_episodes=e,
            remaining_steps=100000-d,remaining_episodes=100-e,status=self.reason,
            env='minerl' if self.phase=='main' else 'mock',parameter_updating=self.phase=='main',pid=os.getpid()))
    def allowed(self):
        return self.d<min(self.steps,100000-self.prior[0])
    def available(self):
        return self.allowed() and self.e<min(self.worlds,100-self.prior[1])
    def start(self):
        if self.active or not self.available():raise RuntimeError('no free world slot')
        self.active=True
        self.e+=1
        self.reason='reset'
        self.flush()
    def reserve(self):
        if not self.active or not self.allowed():raise RuntimeError('no free decision slot')
        self.d+=1
        self.reason='training'
        self.flush()

class Game:
    def __init__(self,folder,smoke=False,train=True):
        self.smoke=smoke
        self.env=None
        if not smoke:
            self.log=(folder/'game.log').open('ab')
            self.proc=subprocess.Popen(['wsl.exe','-d','Ubuntu','--cd',str(ROOT),'--',
                '/opt/minecraft-agent4/env38/bin/python','-u','-B','presentation/d14_game.py',
                'train' if train else 'eval'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
    def ask(self,cmd,data):
        pickle.dump((cmd,data),self.proc.stdin,protocol=4)
        self.proc.stdin.flush()
        if cmd!='close':return pickle.load(self.proc.stdout)
    def reset(self,seed):
        if self.smoke:
            from mc_rl.mock_env import MockSurviveEnv
            self.env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=True)
            return self.env.reset(),self.env
        raw,noop=self.ask('reset',int(seed))
        return raw,SimpleNamespace(action_repeat=1,action_space=SimpleNamespace(no_op=lambda:noop.copy()))
    def step(self,act):
        if self.smoke:
            raw,_,done,info=self.env.step(act)
            return raw,done,int(info['survival_steps']),bool(info.get('alive',True))
        return self.ask('step',{k:v.tolist() if isinstance(v,(np.ndarray,np.generic)) else v for k,v in act.items()})
    def close(self):
        if self.smoke:return
        try:self.ask('close',None)
        except OSError:pass
        try:self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:self.proc.terminate()
        self.log.close()

class StopWorld(Exception):pass

class TrainingAgent(Final):
    def _choose_phase1(self,decision,obs,state,log):
        run=self.run
        run.boundary(self,obs)
        action,source=super()._choose_phase1(decision,obs,state,log)
        rec=self.last_transition
        assert rec and rec.tick==run.tick and rec.action==MACRO_INDEX[action]
        assert rec.support[rec.action] and rec.effective[rec.action] and rec.course[rec.action]
        if not rec.actor_eligible:assert rec.old_logp==0.
        label=-1
        name=rec.condition
        status=proposal=context=None
        if (not run.smoke and name in TRAIN_CONDITIONS and self.frames and
            self.frames[-1][0]==self.mem.decisions and self.frames[-1][1]==0):
            st=snapshot(run.public,self.mem)
            mask=rec.effective.numpy()
            priv,q=run.teacher.query(run.raw,obs,st,name,mask,action)
            label,status=verified(name,q,priv,dict(course_mask=obs['mask'],effective_mask=mask,
                      student_action=rec.action,state_before=st),obs['pov'],run.seen,self.mem.ticks)
            proposal=q.get('action')
            if label>=0:
                context=history(self.frames)
                run.live+=1
        run.budget.reserve()
        if run.dusk is not None and name=='survival/hold_night' and run.first_hold is None:
            run.first_hold=dict(tick=rec.tick,before_sunset=rec.tick<SUNSET_TICK,
                reason=('relocation_exhausted' if self.hut.finished else
                        'controller_sealed' if self.hut.sealed_at is not None else 'other'),
                scored_at_entry='shelter' in run.tracker.done,
                max_depth=run.tracker.shaft_depth,previous_action=self.pending)
            announce('FIRST_HOLD '+dump(run.first_hold))
        run.pending=dict(x=run.x(obs),sample=rec,action=action,label=label,tick=self.mem.ticks,
                         wood_label=label>=0,context=context)
        run.counts[source]+=1
        append(run.path/'decisions.jsonl',dict(step=run.budget.d,world=run.budget.e,task=run.task.name,
            seed=run.seed,tick=rec.tick,action=action,condition=name,source=source,proposed=MACROS[rec.proposed],
            actor=rec.actor_eligible,support=rec.support.nonzero().flatten().tolist(),
            logp=rec.old_logp,expert=proposal,reason=status,label=label))
        return action,source

GUARD=dict(single_drop=.20,mean_drop=.045,min_samples=30,patience=3)

def check_guard(delta,counts,previous):
    # Each skill has its own streak. Small sets only contribute to a broader decline.
    weights={k:min(1.,counts[k]/GUARD['min_samples']) for k in delta}
    mean=sum(weights[k]*v for k,v in delta.items())/sum(weights.values())
    flags={k:counts[k]>=GUARD['min_samples'] and v < -GUARD['single_drop'] for k,v in delta.items()}
    flags['overall']=mean < -GUARD['mean_drop'] and sum(v<0 for v in delta.values())>=2
    streak={k:previous.get(k,0)+1 if bad else 0 for k,bad in flags.items()}
    return streak,mean,[k for k,n in streak.items() if n>=GUARD['patience']]

class Run:
    curriculum=True
    def __init__(self,phase,resume=False,*,out=OUT,schedule=None):
        self.smoke=phase=='smoke'
        self.schedule=schedule
        self.path=out/phase
        self.path.mkdir(exist_ok=resume)
        self.last=self.path/'last.pt'
        if resume:assert self.last.exists()
        self.model=Learner()
        self.budget=Budget(self.path,phase,[0,0] if self.smoke else PRIOR)
        self.episodes=rows(self.path/'episodes.jsonl')
        self.oldticks=sum(r['ticks'] for r in self.episodes)
        self.base=self.model.check()
        self.guard_counts=self.model.counts
        self.guard_streak={}
        if self.last.exists():
            checkpoint=torch.load(self.last,map_location='cpu',weights_only=True)
            assert checkpoint['decision_steps']<=self.budget.d
            self.model.restore(checkpoint)
            self.guard_streak=checkpoint.get('guard_streak',{})
            announce('RESUME update=%d charged=%d worlds=%d'%(self.model.updates,self.budget.d,self.budget.e))
        else:
            write(self.path/'initial_validation.json',self.base)
            save(self.last,dict(**self.model.checkpoint(),decision_steps=self.budget.d))
        cfg=dict(**CFG,env='mock' if self.smoke else 'minerl',total_steps=self.budget.steps,
                 death_rule='env_dead_or_observed_dead_or_life_le_zero',shelter_window='full_episode',
                 max_episodes=self.budget.worlds,prior=self.budget.prior,
                 cycle=CYCLE,train_horizons=HORIZONS,device=torch.cuda.get_device_name(),
                 action_repeat=1,seed_start=91824000,skill_guard=GUARD,validation_counts=self.guard_counts,
                 init='runs/bc/agent3_final/bc.pt',promotion='2 of last 3 successes within next limit',
                 source={str(f.relative_to(ROOT)):file_sha(f) for f in
                         [*sorted((ROOT/'presentation').glob('d14*.py')),ROOT/'mc_rl/ppo.py',OUT/'examples.pt',
                          ROOT/'mc_rl/agent3_final.py',ROOT/'mc_rl/agent3_actions.py',ROOT/'mc_rl/tasks.py']})
        if schedule is not None:
            assert not self.smoke and len(schedule)==self.budget.worlds
            cfg.pop('seed_start')
            cfg.pop('cycle')
            cfg.update(schedule=schedule,seed_overlap_with_evaluation=True,
                       budget_scope='independent experiment plus inherited Agent 3 interactions only')
            previous=self.path/'config.json'
            if resume:
                old=read_json(previous)
                assert old['schedule']==schedule and old['source']==cfg['source']
            announce('FIXED SCHEDULE '+dump(dict(Counter(row['task'] for row in schedule))))
        else:
            announce('CURRICULUM active=%s limits=%s horizons=%s'%(','.join(dict.fromkeys(CYCLE)),LIMITS[phase],dump(HORIZONS)))
        write(self.path/'config.json',cfg)
        append(self.path/'launches.jsonl',dict(time=time.time(),pid=os.getpid(),config=cfg))
        self.since=time.monotonic()
        self.start_d=self.budget.d
        self.stop=False
        self.tick=0
    def x(self,obs):
        return np.concatenate([obs['vec'],np.eye(13,dtype=np.float32)[TASK_INDEX[self.task.name]]])
    def metrics(self,next_x):
        m=self.model
        if not m.buf:return
        if 'lr_end' in CFG:
            fraction=max(self.budget.d/self.budget.steps,(self.budget.e-1)/self.budget.worlds)
            group=m.opt.param_groups[0]
            group['lr']=min(group['lr'],CFG['lr']+(CFG['lr_end']-CFG['lr'])*fraction)
        stats=m.update(next_x,dry=self.smoke)
        totals={}
        for name in sorted({r['task'] for r in self.episodes}):
            subset=[r for r in self.episodes if r['task']==name and r['completed']]
            if not subset:continue
            totals[name]=dict(n=len(subset),score=np.mean([r['score'] for r in subset]),
                success=np.mean([r['success'] for r in subset]),decisions=sum(r['decisions'] for r in subset))
            if self.curriculum:
                totals[name].update(standard_score=np.mean([r['standard_score'] for r in subset]),
                                    standard_success=np.mean([r['standard_success'] for r in subset]))
        stats.update(decision_steps=self.budget.d,total_ticks=self.oldticks+self.tick,
            episodes=sum(bool(r['completed']) for r in self.episodes),charged=self.budget.e,per_task_success=totals,
            curriculum_stage=self.stage,task=self.task.name,seed=self.seed,train_horizon=self.train_horizon)
        if m.updates%5==0 or self.smoke or m.updates==2:
            check=m.check()
            critical=list(check)
            delta={k:check[k]-self.base[k] for k in critical}
            stats.update(validation=check,delta=delta)
            self.guard_streak,mean,triggers=check_guard(delta,self.guard_counts,self.guard_streak)
            stats.update(guard_streak=self.guard_streak,guard_mean=mean,guard_triggers=triggers)
            announce('GUARD update=%d mean_delta=%.4f streak=%s stop=%s'%(
                m.updates,mean,dump({k:n for k,n in self.guard_streak.items() if n}),dump(triggers)))
            if triggers:
                self.stop=True
                stats['guard']='skill_drop'
        if stats['early_stop']:
            m.opt.param_groups[0]['lr']=max(1e-6,m.opt.param_groups[0]['lr']*.5)
        stats['lr']=m.opt.param_groups[0]['lr']
        save(self.last,dict(**m.checkpoint(),decision_steps=self.budget.d,guard_streak=self.guard_streak))
        if m.updates%CFG.get('save_every',10)==0 or self.smoke or m.updates==2:
            save(self.path/('candidate_%04d.pt'%m.updates),m.save_actor())
        append(self.path/'metrics.jsonl',stats)
        stats.setdefault('live_bc_loss',0.)
        announce('UPDATE {update} steps={decision_steps} ticks={total_ticks} finished={episodes} '
                 'net={network_steps} ctrl={ctrl} pg={pg_loss:.4f} vf={vf_loss:.4f} '
                 'entropy={entropy:.3f} KL={approx_kl:.5f} BC={bc_loss:.3f} logp_err={logp_err:.2g} '
                 'approach={approach_reward:.4f} wood_used={wood_used} live_loss={live_bc_loss:.4f}'.format(**stats))
    def boundary(self,agent,obs=None,terminal=False):
        state=snapshot(self.public,agent.mem)
        self.alive=training_alive(self.public,self.alive)
        state['alive']=float(self.alive)
        if not self.alive:
            terminal=True
            self.timeout=False
        if self.pending is None:
            self.tracker.start(state,agent.mem)
            if self.dusk is not None:
                self.dusk.start(state,agent.mem)
            return
        self.history.append(state)
        p=self.pending
        dt=self.tick-p['tick']
        assert dt>0
        reward,new,approach=score_transition(self.tracker,state,p['action'],dt,self.raw,terminal)
        self.approach+=approach
        if not terminal and self.task.stop_on_success and self.tracker.complete:
            more,extra=self.tracker.update(state,'noop',0,final=True)
            reward+=more
            new+=extra
            terminal=True
        if self.dusk is not None:
            # Track all macro transitions from spawn, including earlier quarry digs.
            # This auxiliary diagnostic never contributes to the policy reward.
            self.dusk.update(state,p['action'],dt,final=terminal)
        self.pending=None
        self.ret+=reward
        # Truncation at a short-task horizon bootstraps with the last standard observation.
        if terminal and self.timeout and not (self.task.stop_on_success and self.tracker.complete):
            x=self.x(dict(vec=vectorize(state,agent.task_index)))
            with torch.no_grad():reward+=CFG['gamma']*float(self.model.critic(torch.as_tensor(x,device='cuda')))
        self.model.buf.append(dict(**p,reward=reward,done=terminal,approach=approach))
        append(self.path/'transitions.jsonl',dict(step=self.budget.d,tick=self.tick,
                alive=self.alive,death_penalty=self.tracker.reward_parts.get('death',0.),
                score=self.tracker.score,earned=new,life=state['life'],food=state['food'],
                logs=state['log'],coal=state['coal'],meat=state['meat'],torch=state['torch'],reward=reward,approach=approach,terminal=terminal))
        if self.budget.d%25==0 or new or self.budget.d in (1,5) or p['wood_label'] or approach>0:
            announce('PROGRESS steps=%d/%d world=%d/%d task=%s tick=%d/%d stage=%d score=%.1f logs=%d life=%.1f food=%.1f approach=%.4f live=%d new=%s'%(
                self.budget.d,self.budget.steps,self.budget.e,self.budget.worlds,self.task.name,self.tick,self.train_horizon,self.stage,
                self.tracker.score,state['log'],state['life'],state['food'],self.approach,self.live,','.join(new) or '-'))
        if len(self.model.buf)>=(64 if self.smoke else CFG['rollout_steps']):
            self.metrics(None if terminal else self.x(obs))
        if terminal or self.stop or not self.budget.allowed() or (self.path/'STOP').exists():
            if not terminal:self.metrics(self.x(obs))
            raise StopWorld()
    def world(self,game):
        i=self.budget.e
        if self.schedule is None:
            name=CYCLE[i%len(CYCLE)]
            self.seed=502 if self.smoke else 91824000+i
        else:
            row=self.schedule[i]
            name,self.seed=row['task'],row['seed']
            announce('PHASE %s remaining_steps=%d'%(row['phase'],self.budget.steps-self.budget.d))
        self.stage,self.train_horizon,self.next_limit=curriculum_for(name,self.episodes)
        cutoffs={}
        self.task=get_task(name)
        self.tracker=TaskTracker(self.task)
        self.dusk=TaskTracker(get_task('shelter')) if name in ('nightfall','survive_day') else None
        self.first_hold=None
        self.pending=None
        self.tick=0
        self.counts=Counter()
        self.seen={}
        self.live=0
        self.approach=0.
        self.history=deque(maxlen=8)
        self.ret=0.
        self.budget.start()
        announce('RESET world=%d seed=%d task=%s stage=%d horizon=%d standard=%d'%(
            i+1,self.seed,name,self.stage,self.train_horizon,self.task.horizon))
        self.raw,view=game.reset(self.seed)
        assert self.raw['pov'].shape==(64,64,3)
        if not self.smoke:assert extract(self.raw)['grid'] is not None
        announce('RESET_OK seed=%d pov=64x64 repeat=1'%self.seed)
        a=load_agent(name,sample_moves=True)
        assert a.routes.get('manager') and a.task==name
        a.__class__=TrainingAgent
        a.actor=self.model.sampler
        a.run=self
        self.teacher=TeacherSidecar()
        done=self.timeout=False
        self.alive=True
        while True:
            self.public={k:self.raw[k] for k in STANDARD if k in self.raw}
            self.alive=training_alive(self.public,self.alive)
            final=done or not self.alive or self.tick>=self.train_horizon
            self.timeout=final and not done and self.alive and self.tick>=self.train_horizon
            if not final and self.tick in (self.task.horizon,self.next_limit):
                cutoffs[self.tick]=cutoff_summary(self.tracker,self.pending,self.public,self.tick)
                announce('CUTOFF task=%s tick=%d score=%.1f success=%s'%(
                    name,self.tick,cutoffs[self.tick]['score'],cutoffs[self.tick]['success']))
            try:
                act=a(self.public,view,tick=self.tick,terminal=final)
                if not final and act is not None and a.last_transition is not None:
                    assert a.last_transition.boundary+1==sum(self.counts.values())
                if final or act is None:
                    self.boundary(a,terminal=True)
                    break
            except StopWorld:break
            self.raw,done,t,alive=game.step(act)
            assert t==self.tick+1
            self.tick,self.alive=t,alive
        state=self.tracker.state
        died=not self.alive
        end=bool(done or died or self.timeout or self.task.stop_on_success and self.tracker.complete)
        r=dict(**self.tracker.summary(),seed=self.seed,world=i+1,ticks=self.tick,decisions=sum(self.counts.values()),
            sources=dict(self.counts),life=state['life'],food=state['food'],return_=self.ret,completed=end,
            died=died,death_cause=classify_death(list(self.history)) if died else None,
            dusk_shelter=dict(**self.dusk.summary(),window='full_episode',start_tick=0,end_tick=self.tick,
                              first_hold=self.first_hold,day_seal_tick=self.tracker.done.get('shelter'))
                         if self.dusk is not None else None)
        if self.curriculum:
            standard=cutoffs.get(self.task.horizon,r)
            r.update(stage=self.stage,train_horizon=self.train_horizon,standard_horizon=self.task.horizon,
                     standard_score=standard['score'],standard_success=standard['success'],
                     next_limit=self.next_limit,next_limit_success=cutoffs.get(self.next_limit,r)['success'],
                     cutoffs=cutoffs)
        append(self.path/'episodes.jsonl',r)
        self.episodes.append(r)
        self.budget.active=False
        self.oldticks+=self.tick
        self.tick=0
        announce('WORLD {world} {task} score={score} success={success} ticks={ticks} completed={completed} sources={sources}'.format(**r))
    def run(self):
        game=Game(self.path,self.smoke)
        try:
            while self.budget.available() and not self.stop and not (self.path/'STOP').exists():
                self.world(game)
            self.metrics(None)
            self.budget.reason=('skill_guard' if self.stop else 'stop_file' if (self.path/'STOP').exists()
                else 'decision_cap' if not self.budget.allowed() else 'episode_cap')
            self.budget.flush()
            save(self.path/'final_candidate.pt',self.model.save_actor())
            agent=load_candidate(self.path/'final_candidate.pt')
            assert all(torch.equal(v.cpu(),agent.actor.state_dict()[k]) for k,v in self.model.net.state_dict().items())
            announce('FINISHED '+dump(read_json(self.budget.p)))
        except BaseException:
            self.budget.reason='interrupted'
            self.budget.flush()
            raise
        finally:game.close()

def main(mode):
    import msvcrt
    assert mode in ('main','resume','smoke')
    with (OUT/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        phase='smoke' if mode=='smoke' else 'main'
        if phase=='main':
            proof=read_json(OUT/'smoke/verified.json')
            assert proof['logp_err']<1e-4 and proof['network_steps']>0 and proof['optimizer_steps']==0
        announce('START '+mode+' GPU='+torch.cuda.get_device_name()+' init='+SHA)
        runner=Run(phase,mode=='resume')
        if mode!='resume':
            assert runner.budget.d==runner.budget.e==runner.model.updates==0 and not runner.model.opt.state
            base=torch.load(ROOT/'runs/bc/agent3_final/bc.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(t.cpu(),base['model'][k]) for k,t in runner.model.net.state_dict().items())
            announce('FRESH_INIT_OK DAgger1.4 + M1.3 + fixed controller')
        runner.run()
        if runner.smoke:
            stats=rows(runner.path/'metrics.jsonl')[-1]
            assert stats['network_steps']>0 and stats['bc_loss']>0 and not runner.model.opt.state
            write(runner.path/'verified.json',stats)
            announce('DRY_BACKWARD_OK')

if __name__=='__main__':
    try:main(sys.argv[1])
    except BaseException:
        traceback.print_exc()
        raise SystemExit(1)
