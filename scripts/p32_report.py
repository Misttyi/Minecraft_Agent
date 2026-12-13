"""Separate reused development scores, repeated screens and untouched seeds."""
import csv
import gzip
import json
from statistics import mean

from scripts.p32_receipt import ROOT32 as OUT, account, PREV, SCREEN, ROSTER, NEW
from mc_rl.phase2_dagger.evaluate import file_sha, read_json, write_json

ARMS=dict(base=PREV.parent/"phase3_skills",candidate=PREV.parent/"phase3_skills",
          equipped=PREV,final=OUT,pilot=OUT/"pilot")


def detail(group,arm,task,seed):
    folder=ARMS[arm]/"eval"/arm/f"{task}_{seed}"
    result=read_json(folder/"result.json")
    assert (task,seed,arm)==(result["task"],result["seed"],result["arm"])
    with gzip.open(folder/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==result["decisions"] and rows[-1]["score"]==result["score"]
    logs=[]
    prev=0
    for x in rows:
        ln=int(x["inventory"]["log"])
        logs.extend([x["end"]]*max(0,ln-prev))
        prev=ln
    times=result["first"]
    events=result.get("events",{})
    h=[x for x in rows if (x.get("phase") or "").startswith(("hunting/","goal:hunting"))]
    return dict(group=group,arm=arm,task=task,seed=seed,
        **{k:result[k] for k in ("score","success","decisions","ticks","alive","illegal")},
        logs=len(logs),**{"log%d"%n:logs[n-1] if len(logs)>=n else None for n in (1,2,3,5)},
        chop=result["actions"].get("chop",0),placed=events.get("table_placed",0),
        sword=times.get("wooden_sword"),pickaxe=times.get("wooden_pickaxe"),hunt=len(h),
        armed=sum(x["hand"]=="wooden_sword" for x in h),strikes=sum(x["macro"]=="attack" for x in h),
        meat=times.get("meat"),ate=events.get("ate",0),coal=times.get("coal"),
        cobble=result.get("collected",{}).get("cobblestone",0),torch=times.get("torch"),
        light=events.get("torch_placed",0),seal=result["actions"].get("seal_above",0),
        seal_tick=result["milestones"].get("sealed",result["milestones"].get("shelter")),partial=result.get("partial",""),
        result_sha256=file_sha(folder/"result.json"),trace_sha256=file_sha(folder/"macros.jsonl.gz"))


def stats(rows):
    by={}
    for task in sorted(set(r["task"] for r in rows)):
        rs=[r for r in rows if r["task"]==task]
        by[task]=dict(n=len(rs),points=mean(r["score"] for r in rs),success=sum(r["success"] for r in rs))
    tasks=[r for r in rows if r["task"] not in ("explore","shelter")]
    return dict(n=len(rows),by_task=by,success=sum(r["success"] for r in rows),
                sum_points=sum(r["score"] for r in rows),mean_by_task=mean(v["points"] for v in by.values()),
                resource_tasks=len(tasks),
                early_2400=[sum((r["log%d"%i] or 1e6)<=2400 for r in tasks) for i in (1,2,3,5)],
                eventual=[sum(r["logs"]>=i for r in tasks) for i in (1,2,3,5)])


def patterns(task,seed):
    """Measure repetition without inferring targets, damage or drops from RGB scores."""
    folder=OUT/"eval/final"/f"{task}_{seed}"
    with gzip.open(folder/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    streak=cycles=most=0
    lost=[]
    for i,x in enumerate(rows):
        if i and rows[i-1]["inventory"]["wooden_pickaxe"]>x["inventory"]["wooden_pickaxe"]:
            lost.append(x["end"])
        attack=x["macro"]=="attack" and (x["phase"] or "").startswith("hunting/")
        streak=streak+1 if attack else 0
        most=max(most,streak)
        if i<4 or x["macro"]!="look_level":continue
        group=rows[i-4:i+1]
        if all(q["macro"]=="look_down" for q in group[:4]) and all(
                abs(a-b)<.01 for q in group for a,b in zip(q["pos"],x["pos"])):
            cycles+=1
    return dict(max_consecutive_hunting_attacks=most,
                stationary_four_down_then_level_cycles=cycles,
                pickaxe_inventory_drop_ticks=lost)


def main():
    account("final")
    rows=[]
    summary={}
    for group,worlds,arms in (("development",ROSTER,("base","candidate","equipped","final")),
                             ("screen",SCREEN,("pilot","final")),("fresh",NEW,("final",))):
        summary[group]={}
        for arm in arms:
            rs=[detail(group,arm,t,s) for t,s in worlds]
            rows.extend(rs)
            summary[group][arm]=stats(rs)
    with (PREV/"comparison.csv").open() as f:
        old={(x["arm"],int(x["seed"])):x for x in csv.DictReader(f)}
    for row in rows:
        if row["arm"] not in ("pilot","final"):
            q=old[row["arm"],row["seed"]]
            assert float(q["score"])==row["score"] and q["success"]==str(row["success"])
    with (OUT/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_json(OUT/"scores.json",summary)
    write_json(OUT/"patterns.json",{f"{t}_{s}":patterns(t,s) for t,s in ROSTER+SCREEN+NEW})
    totals={}
    for arm in ("pilot","final"):
        part=[r for r in rows if r["arm"]==arm]
        st=read_json(ARMS[arm]/"stage.json")
        totals[arm]=dict(starts=len(part),ticks=sum(r["ticks"] for r in part),decisions=sum(r["decisions"] for r in part))
        assert all(st["eval_"+k]==v for k,v in totals[arm].items())
    total={k:sum(p[k] for p in totals.values()) for k in totals["pilot"]}
    assert total["starts"]==28 and len(rows)==70
    prior=read_json(PREV/"budget.json")
    budget=dict(prior=prior,inherited=prior["active_if_selected"],new_student_decisions=0,
                training_starts=0,expert_queries=0,interventions=0,added_demonstrations=0,
                updates=dict(failed_attempt=90,complete_run=450,selected=180,total=540),
                theoretical_before_parallel=prior["theoretical_before_parallel"],
                evaluation=totals,total_new_evaluation=total,reused_evaluation=42)
    write_json(OUT/"budget.json",budget)
    for group,arms in summary.items():
        for arm,values in arms.items():
            print(group,arm,{k:v for k,v in values.items() if k!="by_task"})
    print(total)


if __name__=="__main__":
    main()
