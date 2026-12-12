"""Check Phase 3 integration on archived observations. No game scores here."""
from collections import Counter, defaultdict
import json
import hashlib

import numpy as np

from mc_rl.features import vectorize
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.phase3 import load_phase3
from mc_rl.tasks import TASK_INDEX
from mc_rl.phase2_dagger.train import prepare_data
from scripts.phase3_train import A2, OUT, file_sha, write_json
from scripts.phase3_eval import ROSTER, PILOT


def check():
    refs = {name: h for h, name in (l.split(None,1) for l in
            (A2/"SHA256SUMS").read_text().splitlines())}
    for f in A2.rglob("*"):
        if f.is_file() and f.name!="SHA256SUMS" and "__pycache__" not in str(f):
            assert file_sha(f)==refs[f.relative_to(A2).as_posix()]
    files = [json.loads(line) for line in (A2/"manifest.jsonl").read_text().splitlines()]
    seeds = {s for _,s in ROSTER+PILOT}
    assert not seeds.intersection(r["seed"] for r in files)
    assert not seeds.intersection(json.loads((A2/"protocol.json").read_text())["exclusion_superset"])
    worlds = {}
    for r in files:
        assert worlds.setdefault(r["world_id"],r["split"]) == r["split"]
    agent = load_phase3("hunt")
    data, _, _ = prepare_data()
    hand = next(c["column"] for c in data.schema["columns"] if c["name"]=="hand.wooden_sword")
    old_hunt = Counter(r.fine+("/sword" if data.arrays["train"]["vec"][i,hand] else "/other")
                       for i,r in enumerate(data.rows["train"]) if r.skill=="hunting")
    new_hunt = Counter()
    used = set()
    counts, labels = Counter(), defaultdict(Counter)
    for line in (A2/"annotations.jsonl").read_text().splitlines():
        r = json.loads(line)
        name,i = r["frozen_ref"] or (r["path"],r["row"])
        assert (name,i) not in used and r["learnability"]=="current"
        used.add((name,i))
        with np.load(name, allow_pickle=False) as z:
            obs = {k:z[k][i].copy() for k in ("pov","vec","mask")}
            assert z["labels"][i] == r["expert_action"] == MACRO_INDEX[r["executed_action"]]
        assert obs["pov"].dtype == np.uint8 and obs["pov"].shape == (64,64,3)
        assert obs["vec"].dtype == np.float32 and obs["vec"].shape == (67,)
        assert np.isfinite(obs["vec"]).all()
        assert obs["mask"].dtype == bool and obs["mask"].shape == (33,)
        assert obs["mask"][r["expert_action"]]
        for k in obs:
            assert hashlib.sha256(obs[k].tobytes()).hexdigest()==r[k+"_sha256"], (name,i,k)
        s = r["before"]
        assert np.array_equal(obs["mask"],action_mask(s))
        assert np.allclose(obs["vec"],vectorize(s,TASK_INDEX[r["task"]]),atol=1e-5)
        counts["overlap" if r["frozen_ref"] else r["split"]] += 1
        if not r["frozen_ref"] and r["split"]=="train" and r["skill_id"]=="hunting":
            new_hunt[s["hand"]] += 1
        if r["split"]!="validation":
            continue
        # Independent, one-frame probes, no specialist world or target supplied to policy.
        agent.reset()
        agent.task = r["task"]
        agent.mem.ticks = s["ticks"]
        agent.wood_count = 3 if s["planks"] or s["crafting_table"] or s["table_near"] else s["log"]
        s["pos"] = (s["x"],s["y"],s["z"])
        if r["skill_id"]=="hunting":
            act, _ = agent.local(s,obs,{},True)
        elif r["skill_id"]=="food":
            agent.task = "eat"
            act, _ = agent.schedule(s,obs,{})
        else:
            act, _ = agent.schedule(s,obs,{}) or ("defer", None)
        if act!="defer":
            assert obs["mask"][MACRO_INDEX[act]]
        key = r["condition"]+"/"+r["resource"]
        labels[key]["n"] += 1
        labels[key]["exact"] += int(act==r["executed_action"])
    assert counts=={"overlap":28,"train":123,"validation":71}
    assert not agent.skills.training
    assert all(p.grad is None for p in agent.skills.parameters())
    write_json(OUT/"checks.json",dict(rows=counts, validation_probes=labels,
                                distinct_worlds=len(worlds), inputs=len(used),
                                train_hunt_v2=old_hunt, train_hunt_new=new_hunt))
    print(counts,dict(labels))


if __name__=="__main__":
    check()
