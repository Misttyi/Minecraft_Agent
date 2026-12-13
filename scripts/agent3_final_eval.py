"""Twelve matched development episodes, frozen deterministic candidate."""
from collections import Counter
import sys

from mc_rl.agent3_final import ROOT, ROOT14, SHA, load_agent, file_sha
from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.evaluate import write_json
from scripts.phase3_eval import episode, ROSTER
from scripts.p32_eval import NEW
from survive_day.constants import EVAL_SEEDS

SCHEDULE = ROSTER[:10] + [NEW[0], ROSTER[-1]]
ARM = "agent3"
FIXED = "dry_site"
assert not set(EVAL_SEEDS).intersection(s for t,s in SCHEDULE)
assert len(set(SCHEDULE))==12


def run(shard,retake=None):
    assert shard in (0,1)
    assert file_sha(ROOT/"bc.pt")==file_sha(ROOT14/"bc.pt")==SHA
    arm=FIXED if retake else ARM
    for task,seed in ([next(pair for pair in SCHEDULE if pair[0]==retake)] if retake else SCHEDULE[shard::2]):
        d=ROOT/"eval"/arm/f"{task}_{seed}"
        if (d/"controller.json").exists():
            continue
        assert not d.exists()
        agent=load_agent(task)
        r=episode(arm,task,seed,dest=ROOT,factory=lambda name:agent)
        assert r["illegal"]==0 and len(agent.boundaries)==r["decisions"]
        entries=agent.boundaries
        assert all(b["behavior_logp"]==0 and not b["actor_eligible"] and
                   b["support"][MACRO_INDEX[b["action"]]] and
                   b["final_action"]==MACRO_INDEX[b["action"]] for b in entries)
        write_json(d/"controller.json",dict(
            stages=Counter(b["stage"] for b in entries),
            vetoes=sum(bool(b.get("veto")) for b in entries),
            confirmed=sum(b["paired_view"] for b in entries),
            openings=[(b["tick"],b["grid"],b["action"]) for b in entries
                     if b.get("grid") and (b.get("veto") or b["stage"]=="contact")],
            exits=agent.aborts,reopened=agent.guard.reopened,
            shelter_recoveries=agent.hut.m.diagnostics,hold=agent.hut.finished,
            local_rechecks=agent.hut.local_rechecks,temporal=agent.visits,deterministic_verified=len(entries)))


if __name__=="__main__":
    if sys.argv[1] in ("shelter","nightfall"):
        run(0,sys.argv[1])
    else:
        run(int(sys.argv[1]))
