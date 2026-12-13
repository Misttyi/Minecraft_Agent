"""Replacement for the one-tick nonterminal run, within the original cap."""
import sys
from collections import Counter
from scripts.dagger14_eval import ROOT14,ARM,episode,load_dagger14,write_json,read_json,NEW

RETRY="retry14"
REPLACE=("wood",97351002)
EXTRA=[REPLACE]+[r for r in NEW if r[0]!="eat"]


def run():
    root=ROOT14/"eval"
    d=root/ARM/"wood_97351002"
    broken=read_json(d/"result.json")
    assert broken["ticks"]==1 and broken["life"]==20 and broken["alive"]
    for task,seed in EXTRA:
        arm=RETRY if (task,seed)==REPLACE else ARM
        target=root/arm/f"{task}_{seed}"
        if (target/"controller.json").exists():continue
        assert not target.exists()
        assert len(list(root.glob("*/*/launch.json")))<23
        agent=load_dagger14(task)
        result=episode(arm,task,seed,dest=ROOT14,factory=lambda name:agent)
        assert not result["illegal"]
        guard=Counter(x["action"] for x in agent.boundaries if "feedback" in x)
        write_json(target/"controller.json",dict(temporal_calls=agent.visits,
                   exit_sequences=agent.aborts,reorientation_requests=agent.lost,
                   recovery_macros=guard))


if __name__=="__main__":
    run()
