"""Adapter for M1.3 when its live recovery sequence outlasts its retry counter.

The manager resets retry credit by popping the key when it sees progress.
Keep that reset for .get() in start_recovery. Only the outstanding direct
lookup by the actuator can see the previous ordinal until a new attempt.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

from scripts.evaluate_il import Monitor, load, sha
from survive_day.constants import EVAL_SEEDS
from survive_day.eval import AgentEnvView, evaluate, write_report


class AttemptHistory(dict):
    def __init__(self, original):
        super().__init__(original)
        self.removed={}
        self.reads=0

    def pop(self,key,*default):
        if key in self:
            self.removed[key]=self[key]
        return super().pop(key,*default)

    def __missing__(self,key):
        ordinal=self.removed[key]
        self.reads+=1
        return ordinal


class RecoveryMonitor(Monitor):
    def __call__(self,obs,env):
        new=self.view is not env
        if new:
            self.reads=0
        action=super().__call__(obs,env)
        memory=self.agent.rule_memory
        if memory is not None:
            if not isinstance(memory.recovery_attempts,AttemptHistory):
                memory.recovery_attempts=AttemptHistory(memory.recovery_attempts)
            attempts=memory.recovery_attempts
            if attempts.reads!=self.reads:
                assert attempts.reads==self.reads+1 and memory.recovery_goal in attempts.removed
                print('M13_ACTIVE_RECOVERY',len(self.steps),self.steps[-1]-1,memory.recovery_goal,
                      attempts.removed[memory.recovery_goal],flush=True)
                self.reads=attempts.reads
        return action


def test(name):
    from io import StringIO
    import numpy as np
    from mc_rl.mock_env import MockSurviveEnv
    from mc_rl.survival_manager import Memory, start_recovery, recovery_step
    agent,_=load(name)
    for ordinal in (1,2):
        mem=Memory(1,'accumulated')
        mem.recovery_attempts=AttemptHistory({'crafting':ordinal-1})
        start_recovery(mem,'crafting','table_reposition',agent.routes['manager'])
        assert mem.recovery_attempts.pop('crafting',None)==ordinal
        mem=deepcopy(mem)
        assert recovery_step(mem) is not None
        assert mem.recovery_attempts[mem.recovery_goal]==ordinal
        assert mem.recovery_attempts.get('crafting',0)==0 and 'crafting' not in mem.recovery_attempts
        start_recovery(mem,'crafting','table_reposition',agent.routes['manager'])
        assert mem.recovery_attempts['crafting']==1
    original=Monitor(agent,StringIO())
    monitored=RecoveryMonitor(load(name)[0],StringIO())
    for seed in (936881,936883):
        env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=False)
        try:
            view=AgentEnvView(env)
            obs=env.reset()
            for _ in range(1024):
                a=original(obs,view)
                b=monitored(obs,view)
                assert a.keys()==b.keys()
                for k in a:
                    np.testing.assert_array_equal(a[k],b[k])
                obs,_,done,_=env.step(b)
                if done:
                    break
        finally:
            env.close()
    assert original.stream.getvalue()==monitored.stream.getvalue()
    print('ADAPTER_OK',name,monitored.steps)


def main(name):
    assert __debug__
    agent,meta=load(name)
    meta.update(recovery_adapter='Preserve popped ordinal for outstanding M1.3 direct lookup only',
                adapter_sha256=sha(Path(__file__)))
    out=Path('results')/(name+'.json')
    out.parent.mkdir(exist_ok=False)
    Path('protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
    with Path('boundaries.jsonl').open('x',buffering=1) as f:
        monitor=RecoveryMonitor(agent,f)
        report=evaluate(monitor)
    assert list(EVAL_SEEDS)==report['seeds'] and report['pov_size']==[64,64]
    assert monitor.steps==[r['survival_steps'] for r in report['episodes']]
    write_report(report,out)
    print('NATIVE_OK',name,report['completed_day_count'],report['median_survival_steps'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        test(sys.argv[2])
    else:
        main(sys.argv[1])
