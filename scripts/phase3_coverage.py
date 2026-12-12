"""Read-only Phase 3 evidence summary. Run from repository root, Python 3.8+."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BC = ROOT / "runs/bc"
BASE = BC / "phase2_dagger_1_2"
DEMO = ROOT / "runs/demo/phase0_v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def coverage():
    schema = read(DEMO / "schema.json")
    trajectories = {t["trajectory_id"]: t for t in lines(DEMO / "trajectories.jsonl")}
    counts = defaultdict(Counter)
    worlds = defaultdict(set)
    for a in lines(DEMO / "annotations.jsonl"):
        t = trajectories[a["trajectory_id"]]
        key = a["skill_id"] + "/" + a["phase_id"]
        action = schema["macros"][a["expert_action"]]
        metrics = ["all"]
        if a["skill_id"] in ("hunting", "food") or key == "crafting/make_supplies":
            metrics.append(key)
        if t["task"] == "torch":
            metrics.extend(["torch/any", "torch/" + action])
        for metric in metrics:
            counts[metric][t["split"]] += 1
            worlds[metric, t["split"]].add(a["world_id"])
    return {key: {side: dict(rows=counts[key][side], worlds=sorted(worlds[key, side]))
                  for side in ("train", "validation")} for key in sorted(counts)}


def episode(path, food_enter):
    rows = list(lines(path))
    states = [r["state"] for r in rows] + [rows[-1]["state_after"]]
    actions = Counter(r["action"] for r in rows)
    return dict(seed=rows[0]["seed"], decisions=len(rows), min_food=min(s["food"] for s in states),
                low_food_no_meat=sum(s["food"] <= food_enter and not s["meat"] for s in states[:-1]),
                requested=Counter(r["requested"]["skill_id"] for r in rows
                                  if r["requested"]["skill_id"] in ("food", "hunting")),
                actions={a: actions[a] for a in ("equip_meat", "eat", "craft_torch", "place_torch")},
                peak={k: max(s[k] for s in states) for k in
                      ("wooden_sword", "wooden_pickaxe", "meat", "cobblestone", "coal", "torch")})


def main():
    food_enter = read(BC / "phase0_manager_v2/config.json")["food_enter"]
    traces = sorted((BASE / "eval/dagger12").glob("seed_*/*.macros.jsonl.gz"))
    games = [episode(f, food_enter) for f in traces]
    records = {r["seed"]: r["decisions"] for r in read(BASE / "eval/results.json")
               if r["arm"] == "dagger12" and r["valid"]}
    assert len(games) == 7 and {g["seed"]: g["decisions"] for g in games} == records
    digest = hashlib.sha256((BASE / "bc.pt").read_bytes()).hexdigest()
    assert digest == read(BASE / "selection.json")["sha256"]
    data = dict(base="ce8c649f10cd74a59cb5906618cfd37c443268ae", weight_sha256=digest,
                frozen_demo_rows=coverage(), food_enter=food_enter, macro_boundary_evidence=games,
                inherited=read(BASE / "budget.json")["active"],
                phase3_spent=dict(training_decisions=0, training_worlds=0, demo_worlds=0,
                                  evaluation_worlds=0, optimizer_updates=0))
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
