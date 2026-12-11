
from collections import Counter,defaultdict
import gzip,json,statistics
from pathlib import Path
import numpy as np
from mc_rl.macros import MACRO_INDEX
from mc_rl.tasks import SUNSET_TICK,TASKS,TASK_INDEX
from scripts.phase1_1_bc import RUN,PROTOCOL,file_sha
out=RUN/"eval/minerl"
summary=json.loads((out/"summary.json").read_text())
budget=json.loads((out/"budget.json").read_text())
all_rows=[]
def read_gz(p):
 with gzip.open(p,"rt",encoding="utf-8") as f:
  return list(map(json.loads,f))
points={m.key:m.points for m in TASKS[TASK_INDEX["survive_day"]].milestones}
for seed in PROTOCOL["minerl"]["seeds"]:
 pref=out/("seed_%s" % seed)
 result=json.loads(pref.with_suffix(".json").read_text())
 rows=read_gz(pref.with_suffix(".macros.jsonl.gz")); steps=read_gz(pref.with_suffix(".steps.jsonl.gz"))
 obs=read_gz(pref.with_suffix(".observations.jsonl.gz"))
 with np.load(pref.with_suffix(".pov.npz"),allow_pickle=False) as ar:
  ticks=ar["ticks"].tolist()
  assert ar["pov"].shape==(len(ticks),64,64,3)
 assert [v["tick"] for v in obs]==ticks
 assert len(steps)==result["game_ticks"]==result["wrapper_calls"]
 assert len(rows)==result["complete_after_states"]
 for row in rows:
  act=MACRO_INDEX[row["action"]]
  assert row["course_mask"][act] and row["effective_mask"][act]
  i,j=row["pov"]["index"],row["pov_after"]["index"]
  assert [ticks[i],ticks[j]]==[row["tick_before"],row["tick_after"]]
  if row["action_source"]=="bc":
   x=obs[i]["actual_model_input"]
   assert x["condition"]==row["actual_condition"] and x["effective_mask"]==row["effective_mask"] and len(x["vec"])==67
 events=[e for e in result["events"] if e["event"]!="displacement"]
 milestones={}
 if any(e["event"]=="wood" for e in events): milestones["log1"]=points["log1"]
 if "log1" in milestones and any(e["event"]=="table" and e["action"]=="craft_table" for e in events):
  milestones["table"]=points["table"]
 seals=[]
 for row in rows:
  if row["action"]=="seal_above" and row["evidence_after"]["placement_consumed"] and row["evidence_after"]["three_deep"] and row["state_after"]["sky"] is False:
   placed=[(s["tick"],s["native"]["place"]) for s in steps[row["tick_before"]:row["tick_after"]] if s["native"]["place"]!="none"]
   if placed:
    seals.append(dict(start=row["tick_before"],end=row["tick_after"],source=row["action_source"],place=placed,
                      pos_before=row["state"]["pos"],pos_after=row["state_after"]["pos"],macro=row["macro_step"]))
 if any(s["end"] <= SUNSET_TICK+600 for s in seals): milestones["shelter"]=points["shelter"]
 for n,k in ((6000,"t6000"),(12000,"t12000"),(18000,"t18000"),(23800,"t24000")):
  if result["game_ticks"]>=n and (result["alive"] or result["game_ticks"]>n):
   milestones[k]=points[k]
 if "t12000" in milestones and result["status"] not in ("failed","wall_cap") and steps[-1]["raw_food"] is not None and steps[-1]["raw_food"]>=10:
  milestones["fed"]=points["fed"]
 v=Counter()
 keys=("craft_planks","craft_stick","craft_table","place_table","craft_pickaxe","craft_sword","eat","craft_torch","place_torch","craft_furnace","place_furnace","smelt_meat")
 for row in rows:
  for a in keys:
   v[a]+=int(row["course_mask"][MACRO_INDEX[a]])
 sources=defaultdict(Counter)
 for row in rows:
  if row["actual_condition"]:
   sources[row["actual_condition"]][row["action"]]+=1
 evidence={e["event"]:e for e in reversed(events)}
 actual_production={e["event"]:e for e in reversed(events) if e["action"]=="craft_table" or e["event"]!="table"}
 delayed=[r["tick_after"] for r in rows if r["state_after"]["crafting_table"]>r["state"]["crafting_table"] and r["action"] not in ("craft_table","chop")]
 target_reactions=Counter(x["requested"]["reason"] for x in rows)
 gather=[x for x in rows if x["actual_condition"]=="goal:gathering" and x["action"]=="chop"]
 wood_ticks=[e["tick"] for e in events if e["event"]=="wood"]
 # Distinguish adjacent inventory change from the longer 144-tick window.
 longer=sum(any(x["tick_before"] < t <= x["tick_before"]+144 for t in wood_ticks) for x in gather)
 row=dict(seed=seed,alive=result["alive"],completed_day=result["completed_day"],tick=result["game_ticks"],bc=result["bc_macros"],
   skill_points=sum(milestones.get(k,0) for k in ("log1","table","shelter")),skill_denominator=20,milestones=milestones,
   survive_day_milestone_score=sum(milestones.values()),survive_day_milestone_denominator=sum(points.values()),
   first_events=actual_production,seal=seals,table_chop_count=len(result["table_chops"]),other_table_pickup_ticks=delayed,
   legal_boundaries=v,food_stats=result["food_observations"],dig_or_seal_actions=[(x["tick_before"],x["tick_after"],x["action"],x["state"]["pos"],x["state_after"]["pos"]) for x in rows if x["requested"]["skill_id"]=="shelter" and x["action"] in ("dig_down","seal_above")],
   conditions=dict(sources),gather_chops=len(gather),gather_chops_with_immediate_log=sum(x["state_after"]["log"]>x["state"]["log"] for x in gather),
   gather_chops_with_log_in_144_ticks=longer,
   recipe_outcomes=Counter(x["status"] for x in rows if x.get("recipe_opportunity")),transitions=dict(target_reactions))
 all_rows.append(row)
assert len(all_rows)==3
assert budget["spent"]["real_launches"]<=3 and budget["spent"]["game_ticks"]<=71400 and budget["spent"]["macro_decisions"]<=8925 and budget["spent"]["elapsed_seconds"]<=3600
assert all(r["alive"] is not None for r in all_rows)
receipt=dict(seed_count=len(all_rows),lock_sha256=file_sha(RUN/"lock.json"),evaluation_gate=summary["gates"],
             median_survival_ticks=statistics.median(row["tick"] for row in all_rows),
             completed_days=sum(r["completed_day"] for r in all_rows),actual_budget=budget["spent"],
             replay_integrity={"illegal_macros":0,"all_raw_standard_boundary_vectors_aligned":True},episodes=all_rows)
target=out/"evidence_review.json"
target.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
for row in all_rows:
 print(json.dumps({k:row[k] for k in ("seed","alive","completed_day","tick","bc","milestones","survive_day_milestone_score",
                                      "first_events","seal","legal_boundaries","table_chop_count","other_table_pickup_ticks",
                                      "gather_chops","gather_chops_with_immediate_log","gather_chops_with_log_in_144_ticks",
                                      "food_stats","recipe_outcomes")}))
print(json.dumps({"gates":summary["gates"],"budget":budget}))
