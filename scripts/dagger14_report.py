"""Rebuild paired evidence and costs without creating a world."""
import csv
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from scripts.dagger14_eval import GROUPS,ARM,ROOT14 as OUT
from scripts.dagger14_extra import RETRY,REPLACE,EXTRA
from scripts.p32_receipt import verify
from scripts.p32_report import ARMS,detail,stats
from mc_rl.phase32 import ROOT32
from mc_rl.phase2_dagger.evaluate import file_sha,read_json,write_json


def trace_stats(folder):
    with gzip.open(folder/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    streak=0
    max_strikes=0
    cycles=0
    memory=assoc=decision=match=0
    movement=reward=full=0
    attempts=0
    for i,x in enumerate(rows):
        grid=x.get("grid")
        if grid:
            decision+=1
            match+=int(grid[3]==x["macro"])
            if len(grid)>=9:
                memory+=int(grid[7]>1)
                assoc+=int(bool(grid[8]))
        streak=streak+1 if x["macro"]=="attack" and x["phase"].startswith("hunting/") else 0
        max_strikes=max(max_strikes,streak)
        if x["macro"]!="look_level":continue
        if i>=4 and all(q["macro"]=="look_down" and math.dist(x["pos"],q["pos"])<.01
                         for q in rows[i-4:i]):cycles+=1
        # Surface exit prefix is unique to the cross-skill guard in this policy.
        if i+1<len(rows) and x["phase"]=="goal:navigation" and rows[i+1]["macro"]=="back":
            attempts+=1
            if i+10>=len(rows):continue
            full+=1
            movement+=int(math.dist(x["pos"],rows[i+10]["pos"])>=3.5)
            reward+=int(any(q["inventory"][k]>x["inventory"][k] for q in rows[i+1:i+31]
                            for k in ("log","meat","coal")))
    return dict(max_hunting_strikes=max_strikes,down_level_cycles=cycles,
                spatial_calls=decision,macro_matches_prediction=match,linked_calls=memory,
                prior_applied=assoc,surface_prefix=attempts,surface_observable=full,
                moved_after_10=movement,resource_within_30=reward)


def paired(group,task,seed):
    ARMS[ARM]=OUT
    ARMS[RETRY]=OUT
    rows=[]
    for arm in ("final",RETRY if (task,seed)==REPLACE else ARM):
        root=ARMS[arm]
        folder=root/"eval"/arm/f"{task}_{seed}"
        r=detail(group,arm,task,seed)
        verify(root,arm,task,seed)
        r.update(trace_stats(folder))
        if arm!= "final":
            controller=read_json(folder/"controller.json")
            assert r["spatial_calls"]==controller["temporal_calls"]
            r.update(exits=controller["exit_sequences"],reacquire=controller["reorientation_requests"],
                     recovery=sum(controller["recovery_macros"].values()))
        else:
            r.update(exits=None,reacquire=None,recovery=None)
        r["receipt_arm"]=arm
        r["arm"]="DAgger1.3" if arm=="final" else "DAgger1.4"
        rows.append(r)
    return rows


def run():
    scores={}
    accounting={}
    details=[]
    n=0
    failed=OUT/"eval"/ARM/"wood_97532005"
    bad=read_json(failed/"launch.json")
    assert not (failed/"result.json").exists() and bad["decisions"]==0
    stale=read_json(OUT/"eval"/ARM/"wood_97351002/result.json")
    assert stale["ticks"]==stale["decisions"]==1 and stale["alive"]
    accounting["excluded"]=dict(starts=2,decisions=1,ticks=1)
    for group,schedule in dict(screen=GROUPS["screen"][:4],main=GROUPS["main"],transfer=EXTRA[1:]).items():
        rows=[r for t,s in schedule for r in paired(group,t,s)]
        scores[group]={}
        for arm in ("DAgger1.3","DAgger1.4"):
            subset=[r for r in rows if r["arm"]==arm]
            assert len(subset)==len(schedule) and len({r["seed"] for r in subset})==len(schedule)
            scores[group][arm]=stats(subset)
            print(group,arm,{k:v for k,v in stats(subset).items() if k!="by_task"})
        accounting[group]=dict(starts=len(schedule),decisions=sum(r["decisions"] for r in subset),
                               ticks=sum(r["ticks"] for r in subset))
        n+=len(schedule)
        details.extend(rows)
    assert n+2==len(list((OUT/"eval").glob("*/*/launch.json")))==23
    with (OUT/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(details[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(details)
    write_json(OUT/"scores.json",scores)
    totals={k:sum(g[k] for g in accounting.values()) for k in ("starts","decisions","ticks")}
    print("cost",totals)
    prior=read_json(ROOT32/"budget.json")
    write_json(OUT/"budget.json",dict(inherited=prior["inherited"],prior=prior,offline_updates=360,
        new_training_steps=0,new_training_worlds=0,new_demonstrations=0,interventions=0,expert_queries=0,
        evaluation=accounting,total=totals,reused_evaluation=n,invalid={"wood_97532005":"reset failed before first observation",
           "wood_97351002":"one tick, full health, alive, mission ended; repeat in retry14"}))
    deps=read_json(ROOT32/"release.json")
    files=list(OUT.glob("*.*"))+list((OUT/"eval").glob("*/*/*.*"))
    files+=list(Path("mc_rl").glob("dagger14*.py"))+list(Path("scripts").glob("dagger14*.py"))
    files+=[ROOT32/"release.json",Path("scripts/phase3_eval.py"),Path("scripts/p32_receipt.py"),
            Path("scripts/p32_report.py"),Path("mc_rl/tasks.py")]
    for k,v in deps["sha256"].items():
        assert file_sha(k)==v,k
    write_json(OUT/"release.json",dict(parent="0718d528eb7676fa2dc8dd435e3edb837d384c97",
        training_commit="6922e672b5732ac5f4074298dc3766e18bc82eef",
        factory="mc_rl.dagger14.load_dagger14",repeat=8,macro_limit=4000,resolution=[64,64],
        routes=deps["routes"],conditions=deps["conditions"],sha256={
        f.resolve().relative_to(Path.cwd()).as_posix():file_sha(f) for f in files if f!=OUT/"release.json"}))


if __name__=="__main__":
    run()
