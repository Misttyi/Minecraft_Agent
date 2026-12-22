"""Independent frozen Agent 3 checkpoints, using the original course evaluate()."""
import hashlib
import json
import sys
import time
from pathlib import Path

from survive_day.constants import EVAL_SEEDS, MAX_EPISODE_STEPS
from survive_day.eval import AgentEnvView, agent_pov_size, evaluate, write_report


ROOT = Path(__file__).resolve().parents[1]
CBC = 'phase1_1_bc/conditional'
PINS = {
    CBC: '0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6',
    'phase2_dagger_1_2': '89d889c815db914f914541b9573e929eac1557c9e80264c35dfb9d127dee0dd8',
    'phase3_2': '1371fd6ed8470c1f717f0d4928f2a613b6379d4a0f3cd5e4841d3ad8a8881bd4',
    'dagger14': '10e73914fbe0de71da8afb394693df231032ec004538c1fe7346b6a4bd19228f',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    if name not in ('bc11','dagger14'):
        raise ValueError(name)
    paths = [CBC] if name=='bc11' else list(PINS)
    weights = {p:sha(ROOT/'runs/bc'/p/'bc.pt') for p in paths}
    assert all(weights[p] == PINS[p] for p in paths)
    if name=='bc11':
        from mc_rl.phase2_dagger.evaluate import load_baseline
        agent = load_baseline()
        assert type(agent).__name__=='RecordedAgent'
    else:
        from mc_rl.agent3_final import load_agent
        agent = load_agent('survive_day',sample_moves=False)
        assert type(agent).__name__=='Final' and agent.actor is None and not agent.sample_moves
        assert not agent.spatial.training and not agent.temporal.training
    assert agent.task=='survive_day' and agent_pov_size(agent)==(64,64)
    # The old research recorder can return None at its collection quota.
    # Let the course wrapper alone determine the end of each evaluation.
    original = agent.decision_limit
    agent.decision_limit = MAX_EPISODE_STEPS+1
    return agent,dict(name=name,model=type(agent).__name__,checkpoint_sha256=weights,
        death_adapter='no_op only after SkillAgent returns None on observed death, until native done',
        active_checkpoint=CBC if name=='bc11' else 'dagger14',
        controller='M1.3' if name=='bc11' else 'Agent 3 Final + M1.3',
        original_record_limit=original,record_limit=agent.decision_limit,
        evaluate_sha256=sha(ROOT/'survive_day/eval.py'),script_sha256=sha(Path(__file__)),
        pov_size=[64,64],action_repeat=1,training=False,dapg=False,seeds=EVAL_SEEDS)


class Monitor:
    """Write the existing macro-boundary log after decisions. Never supply seeds to the agent."""
    def __init__(self,agent,stream):
        self.agent=agent
        self.pov_size=agent.pov_size
        self.stream=stream
        self.view=None
        self.steps=[]

    def __call__(self,obs,env):
        if self.view is not env:
            assert env.action_repeat==1
            self.view=env
            self.steps.append(0)
            self.n=0
            print(time.ctime(),'world',len(self.steps),'previous calls',self.steps[:-1],flush=True)
        tick=self.steps[-1]
        action=self.agent(obs,env)
        if action is None:
            # A zero-life observation can precede the native done flag.
            # Never substitute for a failed action on an active policy.
            assert self.agent._ended
            last=self.agent.boundaries[-1]
            dead=last['state']
            assert dead.get('life')==0 or dead.get('alive') is False
            if tick==last['tick']:
                print(time.ctime(),'observed death, waiting for native done',len(self.steps),tick,flush=True)
                self.stream.write(json.dumps(dict(world=len(self.steps),tick=tick,
                    death_wait=True,life=dead.get('life'),alive=dead.get('alive')),
                    default=lambda x:x.item())+'\n')
            self.steps[-1]+=1
            return env.action_space.no_op()
        assert isinstance(action,dict)
        assert self.agent.mem.ticks==tick
        if len(self.agent.boundaries)!=self.n:
            self.n+=1
            assert self.n==len(self.agent.boundaries)
            b=self.agent.boundaries[-1]
            assert b['tick']==tick
            state=b['state']
            keys='life food air sky hand log planks stick crafting_table wooden_sword wooden_pickaxe meat cobblestone coal torch'.split()
            row=dict(world=len(self.steps),tick=tick,action=b['action'],source=b['source'],
                     condition=b.get('actual_condition'),sealed=self.agent.mem.sealed,
                     state={k:state.get(k) for k in keys})
            self.stream.write(json.dumps(row,allow_nan=False,default=lambda x:x.item())+'\n')
        self.steps[-1]+=1
        if self.steps[-1]%2000==0:
            self.stream.flush()
            print(time.ctime(),'world',len(self.steps),'calls',self.steps[-1],'decisions',self.n,flush=True)
        return action


def smoke():
    from io import StringIO
    from mc_rl.mock_env import MockSurviveEnv
    for name in ('bc11','dagger14'):
        agent,meta=load(name)
        monitor=Monitor(agent,StringIO())
        for seed in (936881,936883):
            env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=False)
            try:
                view=AgentEnvView(env)
                obs=env.reset()
                for t in range(400):
                    obs,_,done,_=env.step(monitor(obs,view))
                    if done:
                        break
            finally:
                env.close()
        print('MOCK_OK',meta,monitor.steps,flush=True)
        obs['life_stats']['life']=0.
        obs['life_stats']['is_alive']=True
        assert monitor(obs,view)['attack']==0 and agent._ended
        assert monitor(obs,view)['forward']==0


def main(name):
    if not __debug__:
        raise RuntimeError('Requires assertions')
    if name=='smoke':
        return smoke()
    agent,meta=load(name)
    out=Path('results')/(name+'.json')
    out.parent.mkdir(exist_ok=False)
    Path('protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
    with Path('boundaries.jsonl').open('x',buffering=1) as f:
        monitor=Monitor(agent,f)
        report=evaluate(monitor)
    assert list(EVAL_SEEDS)==report['seeds'] and report['pov_size']==[64,64]
    assert monitor.steps==[r['survival_steps'] for r in report['episodes']],monitor.steps
    write_report(report,out)
    print('NATIVE_OK',name,report['completed_day_count'],report['median_survival_steps'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
