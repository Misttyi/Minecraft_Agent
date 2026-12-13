"""Fixed development schedule. Never enables private observations."""
import sys

from scripts.phase3_eval import episode, ROSTER, PILOT
from scripts.p31_eval import FRESH, PROBE, CONTACT
from mc_rl.phase32 import load_pilot, ROOT32
from mc_rl.phase2_dagger.evaluate import write_json
from survive_day.constants import EVAL_SEEDS

SCREEN=[("wood",97532001+i) for i in range(5)]
NEW=[("tools",97532101),("hunt",97532102),("eat",97532103),("torch",97532104)]
ALL=SCREEN+NEW+ROSTER
assert len(set(s for _,s in ALL))==len(ALL)
assert not {s for _,s in ALL}.intersection(set(EVAL_SEEDS)|{s for _,s in PILOT+FRESH+PROBE+CONTACT})
assert 2*len(SCREEN)+len(ROSTER)+len(NEW)==28


def run(arm,shard):
    assert shard in (0,1)
    if arm=="pilot":
        factory=load_pilot
        out=ROOT32/"pilot"
        runs=SCREEN
    else:
        from mc_rl.phase32_final import load_phase32
        assert arm=="final"
        factory=load_phase32
        out=ROOT32
        runs=ROSTER+SCREEN+NEW
    for task,seed in runs[shard::2]:
        episode(arm,task,seed,dest=out,factory=factory)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
