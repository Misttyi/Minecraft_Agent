"""Offline checks only: provenance, splits, legal skill transitions, loop exit."""
import json
import numpy as np

from mc_rl.phase31 import load_phase31
from mc_rl.features import snapshot
from mc_rl.macros import action_mask,MACROS
from scripts.p31_eval import FRESH,PROBE,CONTACT,ROSTER,PILOT
from scripts.p31_data import OUT, file_sha, write_json, A2, EXPERT


def check():
    meta=json.loads((OUT/"samples.json").read_text())
    z=dict(np.load(OUT/"samples.npz"))
    n=len(meta)
    assert z["pov"].shape==(n,64,64,3) and z["pov"].dtype==np.uint8
    assert z["maps"].shape==(n,3,32,32) and np.isfinite(z["maps"]).all()
    assert (z["maps"]>=0).all() and (z["maps"]<=1).all()
    assert len({r["pov"] for r in meta})==n
    sets={p:{int(r["seed"]) for r in meta if r["split"]==p} for p in ("train","validation")}
    assert not sets["train"]&sets["validation"]
    assert not (sets["train"]|sets["validation"])&{s for _,s in ROSTER+PILOT+FRESH+PROBE+CONTACT}
    hashes=(A2/"SHA256SUMS").read_text()
    assert file_sha(A2/"expert.py")+"  expert.py" in hashes
    for seed in EXPERT:
        for f in ("frames.npz","trace.jsonl.gz","spawn.json"):
            p=A2/"raw"/str(seed)/f
            assert file_sha(p)+"  "+p.relative_to(A2).as_posix() in hashes
    for i,r in enumerate(meta):
        a=z["label"][i]
        assert r["action"]==(MACROS[a] if a>=0 else None)
    agent=load_phase31("hunt",recover=True)
    s=snapshot({})
    s.update(pos=(0.,64.,0.),ticks=1800,torch_placed=False)
    agent.mem.ticks=1800

    def step(expected):
        obs=dict(pov=z["pov"][0],mask=action_mask(s))
        act,route=agent.schedule(s,obs,{})
        assert obs["mask"][MACROS.index(act)]
        assert (route.startswith(expected) or act==expected),(act,route,expected)
    step("goal:")
    agent.wood_count=2
    s["log"]=2
    step("craft_planks")
    s.update(log=0,planks=8)
    step("craft_stick")
    s.update(planks=6,stick=4)
    step("craft_table")
    s.update(planks=2,crafting_table=1)
    step("place_table")
    s.update(crafting_table=0,table_near=True)
    step("craft_sword")
    s.update(wooden_sword=1)
    step("equip_sword")
    agent.task="eat"
    s.update(meat=1,beef=1,food=16)
    step("equip_meat")
    s.update(hand="beef")
    step("eat")
    agent.task="torch"
    s.update(meat=0,beef=0,coal=1)
    step("craft_torch")
    s.update(torch=4,coal=0)
    step("place_torch")
    agent.reset()
    agent.mem.ticks=2000
    def response(obs,log,route):
        return (3., -8.5, -13.5, "look_up",-1.2) if s["pitch"]>-30 else (
                -.34,-5.5,.5,"sprint_jump",-1.7)
    agent.infer=response
    moves=[]
    for k in range(16):
        act=agent.wood(s,{}, {})[0]
        moves.append(act)
        if act=="look_up":s["pitch"]-=15
        if act=="look_level":s["pitch"]=0
    assert "sprint_jump" in moves and "turn_right_big" in moves
    print("checked samples and transitions",n,"loop",moves)


if __name__=="__main__":
    check()
