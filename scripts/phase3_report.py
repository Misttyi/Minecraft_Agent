"""Derive task and interaction receipts only from completed real episodes."""
import csv
import gzip
import json
from collections import Counter
from statistics import mean

from scripts.phase3_eval import OUT, PATHS, ROSTER, PILOT, read_json, write_json, file_sha
from scripts.phase3_train import A2
from mc_rl.tasks import get_task

ARMS = ("base", "candidate")


def receipt(arm, task, seed):
    folder = OUT/"eval"/arm/("%s_%s" % (task,seed))
    r = read_json(folder/"result.json")
    launch = read_json(folder/"launch.json")
    policy = PATHS["dagger12"] if arm=="base" else OUT/"bc.pt"
    assert launch["launches"]==1 and launch["weights"]==file_sha(policy)
    assert (r["task"],r["seed"],r["repeat"],r["horizon"]) == (task,seed,8,get_task(task).horizon)
    with gzip.open(folder/"macros.jsonl.gz","rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows)==r["decisions"] and rows[-1]["end"]==r["ticks"]
    assert rows[0]["start"]==0 and all(a["end"]==b["start"] for a,b in zip(rows,rows[1:]))
    assert r["score"]==rows[-1]["score"]
    assert Counter(x["macro"] for x in rows)==r["actions"]
    assert r["success"]==(get_task(task).success_key in r["milestones"])
    assert r["illegal"]==0 or (r.get("partial") and arm=="base" and task=="tools")
    if arm!="base":
        assert all(x["legal"] for x in rows)
    actions = r["actions"]
    events = r.get("events",{})
    return {**{k:r[k] for k in ("arm","task","seed","score","success","decisions",
                                  "ticks","alive","life","illegal")},
            "first_log":r["first"].get("log"),"logs":r.get("collected",{}).get("log"),
            "placed":events.get("table_placed"),"sword":r["first"].get("wooden_sword"),
            "pickaxe":r["first"].get("wooden_pickaxe"), "chops":actions.get("chop",0),
            "attacks":actions.get("attack",0),"meat":r["first"].get("meat"),
            "ate":events.get("ate"),"min_food":min(x["food"] for x in rows),
            "cobble":r.get("collected",{}).get("cobblestone"),"coal":r["first"].get("coal"),
            "torch":r["first"].get("torch"),"light":events.get("torch_placed"),
            "seal":r["milestones"].get("sealed",r["milestones"].get("shelter")),
            "hunt_routes":sum(x["phase"].startswith(("hunting/","goal:hunting")) for x in rows),
            "hunt_with_sword":sum(x["phase"].startswith(("hunting/","goal:hunting")) and
                                  x["hand"]=="wooden_sword" for x in rows),
            "spatial_calls":sum(bool(x.get("grid")) for x in rows),
            "min_life":min(x["life"] for x in rows),"partial":r.get("partial","")}


def main():
    assert len(set(ROSTER))==len(ROSTER)
    rows = [receipt(a,t,s) for t,s in ROSTER for a in ARMS]
    with open(OUT/"paired.csv","w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,lineterminator="\n",fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pilot = [receipt("followup",t,s) for t,s in PILOT]
    with open(OUT/"followup.csv","w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,lineterminator="\n",fieldnames=list(pilot[0]))
        writer.writeheader()
        writer.writerows(pilot)
    accounts = {"followup":dict(launches=len(pilot), **{
        k:sum(x[k] for x in pilot) for k in ("ticks","decisions")})}
    perf = {}
    for arm in ARMS:
        runs = [r for r in rows if r["arm"]==arm]
        assert len(list((OUT/"eval"/arm).glob("*/launch.json")))==len(runs)
        accounts[arm] = dict(launches=len(runs), **{k:sum(x[k] for x in runs)
                                                   for k in ("ticks","decisions")})
        for task in dict(ROSTER):
            task_runs = [r for r in runs if r["task"]==task]
            perf.setdefault(task,{})[arm] = dict(n=len(task_runs),
                mean_score=mean(r["score"] for r in task_runs),
                successes=sum(r["success"] for r in task_runs))
    write_json(OUT/"scores.json",perf)
    prior = read_json(PATHS["dagger12"].parent/"budget.json")
    budget = dict(phase2=prior, inherited=prior["active"],
                  added_student=dict(decisions=0,episodes=0,queries=0,interventions=0),
                  expert_separate=read_json(A2/"budget.json"),
                  offline_updates=read_json(OUT/"training.json")["updates"],
                  real_eval_separate=accounts, active=prior["active"],
                  unallocated_before_agent4=prior["remaining"])
    write_json(OUT/"budget.json",budget)
    print(perf, accounts)


if __name__=="__main__":
    main()
