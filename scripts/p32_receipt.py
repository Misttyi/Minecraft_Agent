"""Verify physical receipts without starting Minecraft."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from mc_rl.phase32 import ROOT32, load_pilot, HARVEST
from mc_rl.phase2_dagger.evaluate import write_json,read_json,file_sha
from scripts.p32_eval import SCREEN,ROSTER,NEW
from mc_rl.tasks import get_task

PREV=ROOT32.parent/"phase3_1"


def test_control():
    agent=load_pilot()
    agent.reset()
    agent.aim=lambda *args:(2.,0.,0.,"chop",1.)
    s=dict(x=0,z=0,pitch=0)
    for a in ("chop","chop","forward"):
        actual,condition=agent.wood(s,None,{})
        assert a==actual and (a!="chop" or condition==HARVEST)
        agent.pending=a
        agent.mem.ticks+=48
    agent.budget=15
    assert agent.wood(s,None,{})[0]=="look_level"
    assert len(agent.exit_plan)==3


def verify(root,arm,task,seed):
    d=root/"eval"/arm/f"{task}_{seed}"
    r=read_json(d/"result.json")
    launch=read_json(d/"launch.json")
    assert launch["weights"]==file_sha(root/"bc.pt")==r["weights"]
    assert all(launch[k]==r[k] for k in ("task","arm","seed","decisions","ticks","launches"))
    assert (task,seed,arm,8,get_task(task).horizon,1)==tuple(
        r[k] for k in ("task","seed","arm","repeat","horizon","launches"))
    with gzip.open(d/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==r["decisions"] and rows[-1]["end"]==r["ticks"]
    assert rows[0]["start"]==0 and all(a["end"]==b["start"] for a,b in zip(rows,rows[1:]))
    assert rows[-1]["score"]==r["score"] and r["success"]==(get_task(task).success_key in r["milestones"])
    assert not r["illegal"] and all(x["legal"] for x in rows)
    assert Counter(x["macro"] for x in rows)==r["actions"]
    logs=[]
    prev=0
    for row in rows:
        count=int(row["inventory"]["log"])
        logs.extend([row["end"]]*max(0,count-prev))
        prev=count
    assert len(logs)==r["collected"].get("log",0)
    return dict(task=task,seed=seed,score=r["score"],success=r["success"],
                decisions=r["decisions"],ticks=r["ticks"],log_ticks=logs,
                chops=r["actions"].get("chop",0),first=r["first"],alive=r["alive"],
                milestones=r["milestones"],events=r.get("events",{}),
                hunts=sum(x["phase"].startswith(("hunting/","goal:hunting")) for x in rows),
                strikes=r["actions"].get("attack",0),illegal=r["illegal"])


def account(arm):
    test_control()
    root=ROOT32/"pilot" if arm=="pilot" else ROOT32
    if arm=="pilot":
        assert file_sha(root/"bc.pt")==file_sha(PREV/"bc.pt")
    else:
        assert arm=="final"
    expected=SCREEN if arm=="pilot" else ROSTER+SCREEN+NEW
    rows=[verify(root,arm,t,s) for t,s in expected]
    assert len(list((root/"eval"/arm).glob("*/launch.json")))==len(rows)
    files=[Path(p) for p in ("scripts/p32_eval.py","mc_rl/phase32.py","scripts/p32_receipt.py",
           "scripts/phase3_eval.py","mc_rl/tasks.py","mc_rl/phase31.py")]
    files+=[root/"bc.pt",PREV/"config.json",PREV/"samples.npz",PREV/"training.json"]
    files+=list((root/"eval"/arm).glob("*/*.*"))
    write_json(root/"stage.json",dict(eval_starts=len(rows),eval_decisions=sum(r["decisions"] for r in rows),
               eval_ticks=sum(r["ticks"] for r in rows),new_training_worlds=0,new_training_steps=0,
               teacher_calls=0,interventions=0,rows=rows,
               sha256={p.resolve().relative_to(Path.cwd()).as_posix():file_sha(p) for p in files}))
    for r in rows:
        print(r["task"],r["seed"],r["score"],r["log_ticks"],r["chops"])


if __name__=="__main__":
    account(sys.argv[1])
