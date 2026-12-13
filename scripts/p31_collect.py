"""Training only. Paired queries at student boundaries with scheduled mixing."""
import gzip
import json
import math
import sys
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from mc_rl import privileged as pr
from mc_rl.macros import MACRO_INDEX
from mc_rl.tasks import get_task
from mc_rl.phase3 import load_phase3
from mc_rl.phase2_dagger.evaluate import file_sha, write_json
from evidence.agent2.phase3_skill_demos import expert as ex
from survive_day.eval import AgentEnvView

OUT = Path("runs/bc/phase3_1")
PLAN = [("hunt",97461101),("torch",97461102),("eat",97461103),("hunt",97461104)]
CAP = 600
packet = {}


def tap():
    # Preserve the unquantized UUID/health and item type before the stock 5-column translation.
    original=pr._build_handlers
    def build():
        grid,table,ray=original()
        class Capture(table):
            def from_hero(self,info):
                packet.clear()
                packet.update(entities=info.get('priv_entities') or [],los=info.get('LineOfSight'),
                              torches=[i for i,v in enumerate(info.get('priv_grid') or []) if v=='torch'])
                return super().from_hero(info)
        return grid,Capture,ray
    pr._build_handlers=build
    for code,key in enumerate(['log','log2','coal','cobblestone','leather','wool','feather','torch'],17):
        assert code not in pr.ENTITY_NAMES and key not in pr.ENTITY_CODES
        pr.ENTITY_NAMES[code]=key
        pr.ENTITY_CODES[key]=code


def encode(x):
    return json.dumps(x, default=lambda v:v.tolist(), allow_nan=False, separators=(",",":"))


def record(slot):
    task,seed=PLAN[slot]
    assert 0<=slot<len(PLAN) and len(PLAN)*CAP<=2400
    root=OUT/"collection"/str(seed)
    root.mkdir(parents=True,exist_ok=False)
    cost=dict(seed=seed, task=task, cap=CAP, resets=1, queries=0, interventions=0,
              decisions=0, ticks=0, closed=False, teacher=file_sha(ex.__file__))
    assert cost["teacher"]=="e56806cad4c8ab1a93a0ec8b2df8aef5331351d02afdce837a64cb72a7f1f19e"
    teacher=ex.Teacher(seed)
    teacher.reset(get_task(task))
    agent=load_phase3(task,followup=True)
    choose=agent._choose_phase1
    collected=Counter()
    tracker=SimpleNamespace(collected=collected,events=Counter(),max_dist=0)
    previous={}
    rows=[]
    frames=[]
    rng=np.random.default_rng(seed)
    fields="x y z yaw pitch ticks life food air light hand log planks stick crafting_table wooden_sword wooden_pickaxe meat coal torch cobblestone".split()

    def query(decision, obs, s, log):
        proposed,source=choose(decision, obs, s, log)
        p=pr.extract(raw)
        assert p is not None
        for k in ("log","wooden_pickaxe","wooden_sword","coal","torch","meat","cobblestone"):
            collected[k]+=max(0,s[k]-previous.get(k,0))
        tracker.max_dist=max(tracker.max_dist,s['dist'])
        if previous.get('crafting_table',0)>s['crafting_table']:
            tracker.events['table_placed']+=1
        previous.update(s)
        ctx=SimpleNamespace(state=s,priv=p,mem=agent.mem,tracker=tracker)
        suggestion,evidence=teacher.decide(ctx,packet)
        candidates=list(ex.targets(s,p,packet,pr.ANIMALS+pr.MEAT_DROPS))
        animals=[e for e in packet["entities"] if pr.observed_entity_name(e) in pr.ANIMALS+pr.MEAT_DROPS]
        i=len(rows)
        need = not s["wooden_pickaxe" if task=="torch" else "wooden_sword"]
        # Give the old policy an initial unassisted prefix. Subsequently mix
        # more heavily during the resource bottleneck and on visible targets.
        beta = 0. if i<16 else (.83 if need and i<220 else .46 if candidates else
                               .64 if task=="torch" else .19)
        if i>440 and not candidates:
            beta=.05
        allowed = (suggestion in MACRO_INDEX and obs["mask"][MACRO_INDEX[suggestion]]
                   and decision.skill_id!="combat" and s["air"]>=290)
        intervene=bool(allowed and suggestion!=proposed and rng.random()<beta)
        executed=suggestion if intervene else proposed
        view=dict(s=s,ray=p["ray"],logs=p["logs"],entities=animals,visible=candidates,
                  expert=suggestion,evidence=evidence,student=proposed,action=executed,
                  phase=log.get("phase3"),grid_bc=log.get("grid"),beta=beta,
                  intervention=intervene,legal=bool(allowed))
        view["s"]={k:s[k] for k in fields}
        rows.append(view)
        frames.append(dict(pov=obs["pov"].copy(),vec=obs["vec"].copy(),mask=obs["mask"].copy(),
                           terrain=np.asarray(p["grid"]).copy()))
        cost["queries"]+=1
        cost["interventions"]+=int(intervene)
        if intervene:
            agent.plan.clear()
            agent.stump.clear()
        return executed, "teacher" if intervene else source

    agent._choose_phase1=query
    write_json(root/"budget.json",cost)
    print("launch",task,seed,flush=True)
    env=pr.make_privileged_env(seed,8,True,(64,64))
    try:
        env_view=AgentEnvView(env)
        raw=env.reset()
        tick=0
        while tick<get_task(task).horizon and (len(rows)<CAP or agent.queue):
            # Filter before the student sees the frame, including at preemption.
            public={k:v for k,v in raw.items() if k in ("pov","inventory","equipped_items","life_stats","location_stats")}
            if len(rows)>=CAP:
                break
            action=agent(public,env_view,tick=tick)
            if action is None:
                break
            raw,_,done,info=env.step(action)
            tick=int(info["survival_steps"])
            cost.update(ticks=tick,decisions=len(rows))
            if len(rows)%100==0 and not agent.queue:
                write_json(root/"budget.json",cost)
                print(seed,len(rows),tick,dict(collected),flush=True)
            if done or agent._torch_placed:
                break
        cost.update(closed=True, gains=collected, visible=sum(bool(r["visible"]) for r in rows))
    finally:
        if frames:
            np.savez_compressed(root/"frames.npz", **{k:np.stack([r[k] for r in frames]) for k in frames[0]})
        with gzip.open(root/"steps.jsonl.gz","wt") as f:
            for r in rows:
                f.write(encode(r)+"\n")
        write_json(root/"budget.json",cost)
        print(cost,flush=True)
        env.close()


if __name__=="__main__":
    tap()
    for slot in sys.argv[1:]:
        record(int(slot))
