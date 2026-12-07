"""Compare the two development replays against advanced v1, without starting Minecraft."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evidence.agent2.audit import stages
from mc_rl.expert import Expert

ROOT = Path(__file__).resolve().parent
CASES = (("hunt", 3603, "navigation"), ("torch", 3604, "mining"))


def metrics(path):
    with np.load(path, allow_pickle=False) as replay:
        meta = json.loads(str(replay["meta"]))
    episode, trace = meta["episode"], meta["trace"]
    assert len(trace) == episode["decisions"] + 1
    events, _, _ = stages(trace)
    result = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "teacher_sha256": episode["teacher_sha256"],
        "end_tick": episode["survival_steps"],
        "course_score": episode["score"],
        "events": {k: v["tick"] for k, v in events.items() if k in {
            "wooden_sword", "found_prey", "hit_with_health_loss", "meat",
            "wooden_pickaxe", "cobblestone", "coal", "torch", "placed_torch",
        }},
    }
    if episode["task"] == "hunt":
        before_attacks = [a for a, b in zip(trace, trace[1:]) if b["macro"] == "attack"]
        result["attacks"] = len(before_attacks)
        result["attacks_aimed_at_block"] = sum(str(r["ray"]).startswith("block:") for r in before_attacks)
        result["attacks_aimed_at_log"] = sum(str(r["ray"]).startswith("block:log@") for r in before_attacks)
        result["end_meat"] = int(trace[-1]["meat"])
    else:
        tail = [r for r in trace if r["ticks"] >= trace[-1]["ticks"] - 3200]
        result["last_3200_actions"] = dict(Counter(r["macro"] for r in tail))
        result["last_3200_horizontal_span"] = [
            round(max(r[k] for r in tail) - min(r[k] for r in tail), 2) for k in ("x", "z")
        ]
        if "local_coal_blocks" in trace[0]:
            result["first_local_coal_tick"] = next(
                (int(r["ticks"]) for r in trace if r["local_coal_blocks"]), None
            )
    return result


def historic_log_attacks(path):
    """Isolate the v1 close-range decision when a trunk occluded a nearby animal."""
    with np.load(path, allow_pickle=False) as replay:
        trace = json.loads(str(replay["meta"]))["trace"]
    expert = Expert()
    decisions = Counter()
    for row, after in zip(trace, trace[1:]):
        ray = row["ray"] or ""
        if after["macro"] != "attack" or not ray.startswith("block:log@"):
            continue
        animals = [e for e in row["targets"] if e["name"] in ("Cow", "Pig")]
        assert row["hand"] == "wooden_sword" and animals
        assert min(e["dx"] ** 2 + e["dz"] ** 2 for e in animals) <= 2.2 ** 2
        expert.reset(None)
        observed = dict(entities=row["targets"], ray=dict(hit="block", type="log", distance=float(ray.split("@")[1])))
        decisions[expert.hunt(dict(row, stuck=0), observed)] += 1
    return dict(decisions)


def main():
    out = {}
    for task, seed, group in CASES:
        name = f"{task}_{seed}"
        out[name] = {
            "v1": metrics(ROOT.parent / "recheck" / group / (name + ".npz")),
            "v2": metrics(ROOT / "replays" / (name + ".npz")),
        }
    out["v2_decisions_on_v1_log_attacks"] = historic_log_attacks(ROOT.parent / "recheck/navigation/hunt_3603.npz")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
