"""Frozen DAgger and evaluation accounting, no game calls."""
from collections import Counter
import csv
import gzip
import json
from statistics import mean
from scripts.phase3_report import receipt
from scripts.p31_eval import OUT, ROSTER, FRESH, PROBE, CONTACT, write_json
from scripts.p31_data import student, prey, project, file_sha
from mc_rl.privileged import ANIMALS,MEAT_DROPS,observed_entity_name
from mc_rl.tasks import get_task


def read(p):
    return json.loads(p.read_text())


def stages(rows):
    total=Counter()
    for i,r in enumerate(rows):
        if r["hand"]=="wooden_sword":total["sword"]+=1
        if "hunt" in (r["phase"] or ""):total["hunt_route"]+=1
        if r["near"]:total["nearby"]+=1
        seen=[v for v in r["visible"] if v[3] in ANIMALS]
        if seen:
            total["projected"]+=1
            if r["hand"]=="wooden_sword":total["sword_projected"]+=1
            if "hunt" in (r["phase"] or ""):
                total["hunt_projected"]+=1
                grid=r["grid"]
                if grid and grid[-1]==1 and grid[0]>2.7:
                    total["positive"]+=1
                    if any(abs(31.5+grid[1]*2-x)<=6 and abs(31.5+grid[2]*2-y)<=6 for x,y,*_ in seen):
                        total["aligned"]+=1
            if min(v[2] for v in seen)<=3:total["close_depth"]+=1
            if r["macro"] in ("forward","forward_jump","sprint_jump"):
                total["moving_with_target"]+=1
                if any(t[4] and t[4]==u[4] and t[2]-u[2]>.25 for t in seen
                       for q in rows[i+1:i+4] for u in q["visible"]):
                    total["closed_depth"]+=1
        if any(v[3] in MEAT_DROPS for v in r["visible"]):total["meat_visible"]+=1
        if r["macro"]=="attack":
            total["attacks"]+=1
            if r["ray"].get("type") in ANIMALS:
                total["on_prey"]+=1
                if r["health_drop"]:total["animal_health_drop"]+=1
        if r["meat_delta"]>0:total["meat_gain"]+=r["meat_delta"]
        if r["ore_exposed"]:total["exposed_ore"]+=1
        if r["ray"].get("type")=="coal_ore":
            total["ray_ore"]+=1
            if r["macro"]=="chop":total["chop_ore"]+=1
        if r["coal_delta"]>0:total["coal_gain"]+=r["coal_delta"]
    return total


def aggregate():
    labels=read(OUT/"samples.json")
    cfg=read(OUT/"config.json")
    assert cfg["data"]==file_sha(OUT/"samples.npz")
    out={}
    for folder in sorted((OUT/"collection").iterdir()):
        b=read(folder/"budget.json")
        if not b["decisions"]:
            out[folder.name]=dict(**b,error="missing tracker.events at first query, before env.step")
            continue
        data=list(student(folder))
        assert len(data)==b["decisions"]==b["queries"]
        assert sum(q["intervention"] for _,_,q in data)==b["interventions"]
        tag=Counter()
        rows=[]
        for i,(_,g,r) in enumerate(data):
            s=r["s"]
            nxt=data[min(i+1,len(data)-1)][2]
            life={e.get("id"):e.get("life") for e in nxt["entities"]}
            down=any(e.get("life",0)>life.get(e.get("id"),1000) for e in r["entities"] if "life" in e)
            rows.append(dict(hand=s["hand"],visible=list(prey(r,g)),phase=r["phase"],
                         near=sum(observed_entity_name(e) in ANIMALS for e in r["entities"]),
                         macro=r["action"],grid=None,ray=r["ray"] or {},health_drop=down,
                         ore_exposed=bool((g==6).any()) and int((project(s,g)==6).sum())>=5,
                         coal_delta=nxt["s"]["coal"]-s["coal"],meat_delta=nxt["s"]["meat"]-s["meat"]))
        for r in labels:
            if r["seed"]!=int(folder.name):continue
            tag["unique"]+=1
            if r["action"]:
                q=data[r["step"]][2]
                assert q["expert"]==r["action"] and q["legal"]
                tag["labeled"]+=1
                tag["changed" if r["action"]!=q["student"] else "agreement"]+=1
                tag["wood" if r["route"]==0 else "hunt"]+=1
        out[folder.name]=dict(**b,labels=tag,executed_mix=stages(rows))
    write_json(OUT/"collection_summary.json",out)
    return out


def summarize(arm,task,seed):
    d=OUT/"eval"/arm/("%s_%d"%(task,seed))
    r=read(d/"result.json")
    assert r["weights"]==file_sha(OUT/"bc.pt") and not r["illegal"]
    with gzip.open(d/"macros.jsonl.gz","rt") as f:
        rows=[json.loads(x) for x in f]
    assert len(rows)==r["decisions"] and rows[-1]["end"]==r["ticks"]
    assert all(row["legal"] for row in rows)
    assert all(x["end"]==y["start"] for x,y in zip(rows,rows[1:]))
    assert r["score"]==rows[-1]["score"] and r["success"]==(get_task(task).success_key in r["milestones"])
    hit=r["milestones"].get
    hunt=[x for x in rows if "hunt" in x["phase"]]
    return dict(arm=arm,task=task,seed=seed,score=r["score"],success=r["success"],decisions=len(rows),
                ticks=r["ticks"],alive=r["alive"],first_log=r["first"].get("log"),
                logs=r["collected"].get("log",0),placed=r["events"].get("table_placed",0),
                sword=r["first"].get("wooden_sword"),pickaxe=r["first"].get("wooden_pickaxe"),
                hunt_routes=len(hunt),hunt_with_sword=sum(x["hand"]=="wooden_sword" for x in hunt),
                attacks=r["actions"].get("attack",0),meat=r["first"].get("meat"),ate=r["events"].get("ate",0),
                min_food=min(x["food"] for x in rows),cobble=r["collected"].get("cobblestone",0),
                coal=r["first"].get("coal"),torch=r["first"].get("torch"),light=r["events"].get("torch_placed",0),
                seal=hit("sealed",hit("shelter")),illegal=r["illegal"])


def main():
    events=aggregate()
    rows=[]
    sessions={}
    for arm,worlds in [("equipped",ROSTER),("diagnostic",FRESH),("recovery",PROBE),("contact",CONTACT)]:
        runs=[summarize(arm,t,s) for t,s in worlds]
        assert len(runs)==len(list((OUT/"eval"/arm).glob("*/launch.json")))
        sessions[arm]=dict(starts=len(runs),decisions=sum(r["decisions"] for r in runs),
                           ticks=sum(r["ticks"] for r in runs))
        for r in runs:
            if arm=="equipped":
                for prior in ("base","candidate"):
                    old=receipt(prior,r["task"],r["seed"])
                    rows.append({k:old.get(k) for k in r})
            rows.append(r)
    with (OUT/"comparison.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[-1]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    statuses={}
    for arm,worlds in (("diagnostic",FRESH),("contact",CONTACT)):
        for t,s in worlds:
            key="%s_%d"%(t,s)
            statuses[key]=stages(read(OUT/"eval"/arm/key/"monitor.json"))
    write_json(OUT/"diagnostics.json",statuses)
    perf={}
    for task in dict(ROSTER):
        for arm in ("base","candidate","equipped"):
            runs=[r for r in rows if r["task"]==task and r["arm"]==arm]
            perf.setdefault(task,{})[arm]=dict(n=len(runs),mean=mean(r["score"] for r in runs),
                                                success=sum(r["success"] for r in runs))
    write_json(OUT/"scores.json",perf)
    prev=read(OUT.parent/"phase3_skills"/"budget.json")
    added={k:sum(r[k] for r in events.values()) for k in ("resets","decisions","ticks","queries","interventions")}
    inherited=prev["active"]
    n=inherited["decisions"]+added["decisions"]
    ep=inherited["episodes"]+added["resets"]
    write_json(OUT/"budget.json",dict(prior=prev,training=added,episodes_with_actions=sum(bool(r["decisions"])
               for r in events.values()),active_if_selected=dict(decisions=n,episodes=ep),
               theoretical_before_parallel=dict(decisions=100000-n,episodes=100-ep),
               offline_updates=read(OUT/"training.json")["updates"],new_evaluation=sessions,
               reused_evaluation=28,added_expert_demo_worlds=0))
    print(perf,sessions)


if __name__=="__main__":
    main()
