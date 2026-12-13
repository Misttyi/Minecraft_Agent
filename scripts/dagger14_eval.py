"""Precommitted development roster. No resets for completed or partial runs."""
import sys
from collections import Counter
from mc_rl.dagger14 import load_dagger14,ROOT14
from mc_rl.phase2_dagger.evaluate import write_json,read_json
from scripts.p32_eval import SCREEN,ROSTER,NEW
from scripts.phase3_eval import episode
from survive_day.constants import EVAL_SEEDS

ARM="dagger14"
GROUPS=dict(screen=SCREEN,main=ROSTER,transfer=NEW)
assert len(SCREEN+ROSTER+NEW)==23
assert not {s for _,s in SCREEN+ROSTER+NEW}&set(EVAL_SEEDS)


def run(group,shard):
    assert shard in (0,1)
    for task,seed in GROUPS[group][shard::2]:
        directory=ROOT14/"eval"/ARM/f"{task}_{seed}"
        if (directory/"result.json").exists():continue
        assert not directory.exists()
        agent=load_dagger14(task)
        result=episode(ARM,task,seed,dest=ROOT14,factory=lambda name:agent)
        assert not result["illegal"]
        guard=Counter()
        for entry in agent.boundaries:
            if "feedback" in entry:guard[entry["action"]]+=1
        write_json(directory/"controller.json",dict(temporal_calls=agent.visits,
                   exit_sequences=agent.aborts,reorientation_requests=agent.lost,
                   recovery_macros=guard))


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
