"""Paired standard MineRL evaluation plus a separate diagnostic-only holdout."""
import sys
import json
from pathlib import Path
from scripts.phase3_eval import episode, ROSTER, PILOT, write_json
from mc_rl.phase31 import load_phase31

OUT=Path("runs/bc/phase3_1")
FRESH=[("hunt",97462101),("eat",97462102),("torch",97462103),("hunt",97462104)]


PROBE=[("wood",97463101),("hunt",97463102),("eat",97463103),("torch",97463104)]


CONTACT=[("hunt",97464101),("eat",97464102)]


class Monitor:
    def __init__(self):
        from mc_rl import privileged as pr
        self.factory=pr.make_privileged_env
        self.frames={}
        self.rows=[]

    def split(self,raw,tick,mem):
        from scripts.p31_collect import packet
        from mc_rl.features import snapshot
        from mc_rl import privileged as pr
        state=snapshot(raw,mem)
        p=pr.extract(raw)
        entities=[e for e in packet["entities"] if pr.observed_entity_name(e) in pr.ANIMALS+pr.MEAT_DROPS]
        self.frames[tick]=(state,entities,p)
        return {k:v for k,v in raw.items() if k in ("pov","inventory","equipped_items","life_stats","location_stats")}

    def close_macro(self,last,tick,b,raw,mem):
        from scripts.p31_collect import packet
        from scripts.p31_data import prey,project
        from mc_rl.features import snapshot
        from mc_rl import privileged as pr
        s,entities,p=self.frames[last]
        self.frames.clear()
        after=snapshot(raw,mem)
        visible=list(prey(dict(s=s,entities=entities),p["grid"]))
        lives={e.get("id"):e.get("life") for e in packet["entities"] if "life" in e}
        hit=any(e.get("life",0)>lives.get(e.get("id"),1000) for e in entities)
        ray=p["ray"] or {}
        ore=bool((p["grid"]==6).any()) and int((project(s,p["grid"])==6).sum())>=5
        self.rows.append(dict(tick=last,macro=b["action"],hand=s["hand"],phase=b.get("phase3"),
                        grid=b.get("grid"),near=sum(pr.observed_entity_name(e) in pr.ANIMALS
                        for e in entities),visible=visible,ray=ray,health_drop=hit,ore_exposed=ore,
                        meat_delta=after["meat"]-s["meat"],coal_delta=after["coal"]-s["coal"]))


def main(index):
    from survive_day.constants import EVAL_SEEDS
    from survive_day.survive_specs import require_java8
    require_java8()
    training={int(d.name) for d in (OUT/"collection").iterdir()}
    assert not {s for _,s in ROSTER+FRESH+PROBE+CONTACT}.intersection(training|set(EVAL_SEEDS))
    assert len(set(s for _,s in ROSTER+FRESH+PILOT+PROBE+CONTACT))==len(ROSTER+FRESH+PILOT+PROBE+CONTACT)
    assert index in range(5)
    diag=index in (2,4)
    recovery=index==3
    if diag:
        from scripts.p31_collect import tap
        tap()
    # Two disjoint shards for the main evaluation, no duplicate launches.
    for task,seed in (CONTACT if index==4 else FRESH if diag else PROBE if recovery else ROSTER[index::2]):
        monitor=Monitor() if diag else None
        arm="contact" if index==4 else "diagnostic" if diag else "recovery" if recovery else "equipped"
        result=episode(arm,task,seed,dest=OUT,factory=lambda t:load_phase31(t,recover=recovery,pursuit=index==4),diagnostics=monitor)
        if diag and monitor.rows:
            assert len(monitor.rows)==result["decisions"]
            write_json(OUT/"eval"/arm/("%s_%d"%(task,seed))/"monitor.json",monitor.rows)


if __name__=="__main__":
    main(int(sys.argv[1]))
