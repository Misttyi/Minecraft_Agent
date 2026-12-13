"""Verify all matched real receipts, macro evidence and lineage offline."""
import csv
import gzip
import json
import math
from pathlib import Path
from scripts.agent3_final_eval import ARM, SCHEDULE, ROOT, ROOT14, SHA
from scripts.p32_report import ARMS, detail, stats
from scripts.p32_receipt import verify
from scripts.dagger14_report import trace_stats
from mc_rl.phase2_dagger.evaluate import file_sha, read_json, write_json


FIXED = "dry_site"


def scope(task,seed):
    # Only the immediately preceding local dig can enable the new check.
    with gzip.open(ROOT/"eval"/ARM/f"{task}_{seed}"/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    matches=[]
    for i,(d,x) in enumerate(zip(rows,rows[1:])):
        if d["macro"]!="dig_down" or x["phase"] not in (
            "shelter/dig","shelter/verify","shelter/seal","recovery/reorient","survival/hold_night"):
            continue
        if not i:
            matches.append(dict(tick=x["start"],status="initial_position_not_saved"))
            continue
        before=rows[i-1]["pos"]
        p=d["pos"]
        if math.dist(before[::2],p[::2])<=1 and 2.75<=before[1]-p[1]<=3.25:
            matches.append(dict(tick=x["start"],status=x["macro"],start=before,end=p))
    return matches


def water_window(task,seed):
    with gzip.open(ROOT/"eval"/ARM/f"{task}_{seed}"/"macros.jsonl.gz") as f:
        rows=[json.loads(line) for line in f]
    return [x["start"] for i,x in enumerate(rows) if x["phase"] in (
                "shelter/dig","shelter/verify","shelter/seal","recovery/reorient","survival/hold_night")
            and any(0<x["start"]-p["start"]<=120 and
                    p["phase"].startswith(("water_","air_","recovery/leave_water","recovery/restore_air"))
                    for p in rows[max(0,i-17):i])]


def results():
    ARMS.update(dry_site=ROOT,local_shaft=ROOT,agent3=ROOT,dagger14=ROOT14,retry14=ROOT14)
    rows=[]
    for index,(task,seed) in enumerate(SCHEDULE):
        previous="retry14" if (task,seed)==("wood",97351002) else "dagger14"
        for name,arm in (("DAgger1.3","final"),("DAgger1.4",previous),("candidate",ARM)):
            folder=ARMS[arm]/"eval"/arm/f"{task}_{seed}"
            result=verify(ARMS[arm],arm,task,seed)
            row=detail("core" if index<10 else "case",arm,task,seed)
            assert result["ticks"]>1
            assert not (result["ticks"]<read_json(folder/"result.json")["horizon"]
                        and result["alive"] and not result["success"]),folder
            row.update(trace_stats(folder))
            row.update(arm=name,receipt_arm=arm,reopened=None,exits=None,vetoes=None,
                       confirmed=None)
            if arm in (ARM,FIXED):
                controller=read_json(folder/"controller.json")
                assert controller["deterministic_verified"]==result["decisions"]
                for k in ("reopened","exits","vetoes","confirmed"):
                    row[k]=controller[k]
                assert not any(a=="chop" and g[6]<=0 and g[3] in ("look_up","look_down","turn_left","turn_right")
                               for _,g,a in controller["openings"])
            rows.append(row)
    return rows


def main():
    rows=results()
    assert len(rows)==36 and len(list((ROOT/"eval").glob("*/*/launch.json")))==15
    initial=verify(ROOT,FIXED,*SCHEDULE[6])
    middle=verify(ROOT,"local_shaft",*SCHEDULE[6])
    night=verify(ROOT,FIXED,*SCHEDULE[7])
    windows={str(s):water_window(t,s) for t,s in SCHEDULE}
    print("possible water windows",{s:len(x) for s,x in windows.items() if x})
    scope_check={str(s):scope(t,s) for t,s in SCHEDULE}
    assert all(not scope_check[str(s)] and not windows[str(s)] for t,s in SCHEDULE
               if t not in ("shelter","nightfall"))
    for path in (ROOT/"eval").glob("*/*/controller.json"):
        assert read_json(path)["deterministic_verified"]==read_json(path.parent/"result.json")["decisions"]
    write_json(ROOT/"scope.json",dict(dry_shelter=initial,dry_nightfall=night,local_shaft=middle,possible_water_windows=windows,
                    intermediate="2e54749cc07df073913ab10078f4f85f110b8376",possible_rechecks=scope_check,
                    selected="484136808b84fc50914ecc1f661f803847039c08",
                    retest="c6111a76636a829ad457878094f127bad36dcf5a"))
    with (ROOT/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    score={}
    for name in ("DAgger1.3","DAgger1.4","candidate"):
        group=[r for r in rows if r["arm"]==name]
        score[name]=dict(core=stats(group[:10]),all_matched=stats(group),
            finished_alive=sum(r["alive"] for r in group),
            seals=sum(r["seal"] for r in group),illegal=sum(r["illegal"] for r in group))
        print(name,[(r["task"],r["score"]) for r in group])
    write_json(ROOT/"scores.json",score)
    prior=read_json(ROOT14/"budget.json")
    assert prior["inherited"]==dict(decisions=13531,episodes=13)
    evaluation=dict(starts=len(group),decisions=sum(r["decisions"] for r in group),ticks=sum(r["ticks"] for r in group))
    write_json(ROOT/"budget.json",dict(inherited=prior["inherited"],prior=prior,
        training=dict(new_steps=0,new_episodes=0,updates=0,queries=0,interventions=0,demonstrations=0),
        agent4="independent, no deduction or allocation",matched=evaluation,new_evaluation=dict(starts=15,
        decisions=evaluation["decisions"]+initial["decisions"]+middle["decisions"]+night["decisions"],ticks=evaluation["ticks"]+initial["ticks"]+middle["ticks"]+night["ticks"]),
        reused_evaluations=24,source="runs/bc/dagger14/budget.json"))
    charged=read_json(ROOT/"budget.json")["new_evaluation"]
    receipts=[read_json(p) for p in (ROOT/"eval").glob("*/*/launch.json")]
    assert charged==dict(starts=len(receipts),decisions=sum(r["decisions"] for r in receipts),
                         ticks=sum(r["ticks"] for r in receipts))
    print(evaluation)
    print(read_json(ROOT/"budget.json")["new_evaluation"])
    parent=read_json(ROOT14/"release.json")
    old=read_json(ROOT14.parent/"phase3_2/release.json")
    assert file_sha(ROOT/"bc.pt")==file_sha(ROOT14/"bc.pt")==SHA
    assert parent["conditions"]==old["conditions"] and len(parent["conditions"])==39
    assert parent["routes"]==old["routes"]
    checks={}
    for book in (parent,old):
        for k,h in book["sha256"].items():
            if k.startswith(("mc_rl/","scripts/")) or k.endswith(("bc.pt","routes.json","dispatch.json","condition_map.json")):
                assert file_sha(k)==h,k
                checks[k]=h
    for row in rows:
        d=ARMS[row["receipt_arm"]]/"eval"/row["receipt_arm"]/f'{row["task"]}_{row["seed"]}'
        for leaf in ("launch.json","macros.jsonl.gz","result.json"):
            path=d/leaf
            checks[path.resolve().relative_to(Path.cwd()).as_posix()]=file_sha(path)
    runtime=["scripts/dagger12_eval.py","scripts/phase1_1_bc.py","mc_rl/phase2_dagger/constants.py",
             "mc_rl/phase3.py","mc_rl/phase31.py","mc_rl/phase32.py","mc_rl/phase32_final.py",
             "mc_rl/skill_bc.py","mc_rl/models.py","mc_rl/macros.py",
             "runs/bc/phase2_dagger_1_2/selection.json","runs/bc/phase3_2/release.json",
             "runs/bc/dagger14/budget.json"]
    for f in [*map(Path,runtime),*ROOT.rglob("*.*"),*Path("scripts").glob("agent3_final*.py"),
              *Path("mc_rl").glob("agent3_*.py"),ROOT14/"release.json",ROOT14/"bc.pt",
              Path("scripts/dagger14_diagnosis.py"),Path("scripts/dagger14_report.py")]:
        if f.name!="manifest.json":
            checks[f.resolve().relative_to(Path.cwd()).as_posix()]=file_sha(f)
    write_json(ROOT/"manifest.json",dict(
        selected_commit="484136808b84fc50914ecc1f661f803847039c08",receipt_arm=ARM,
        spatial="runs/bc/phase3_2/bc.pt",conditional="runs/bc/phase2_dagger_1_2/bc.pt",
        factory="mc_rl.agent3_final.load_agent",task="survive_day",sample_moves=False,
        raw_weights_sha256=SHA,weights="runs/bc/dagger14/bc.pt",conditions=parent["conditions"],
        routes=parent["routes"],macro_limit=4000,repeat=8,pov=[64,64,3],vec=67,macros=33,
        dependencies_and_evidence=checks))


if __name__=="__main__":
    main()
