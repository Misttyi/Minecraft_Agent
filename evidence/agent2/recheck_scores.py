"""Rebuild the teacher-only comparison from complete, unmodified real replays."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evidence.agent2.audit import stages
from survive_day.constants import EVAL_SEEDS


ROOT = Path(__file__).resolve().parent / "recheck"
SEEDS = {
    "previous": (3500, 3502),
    "pilot": (3500, 3502),
    "frozen": (3511, 3512, 3520, 3522, 3531),
    "navigation": (3600, 3601, 3602, 3603, 3604),
    "mining": (3600, 3601, 3602, 3603, 3604),
    "mine_dev": (3520,),
    "torch_control": (3600, 3601, 3602, 3603, 3604),
    "meal": (3650, 3651, 3652, 3653, 3654),
    "day": (3702,),
}
TASK_EVENT = {"hunt": "meat", "eat": "meal", "torch": "placed_torch", "survive_day": "roof_at_three"}
TASKS = {
    "previous": ("hunt", "eat", "torch"), "pilot": ("hunt", "eat", "torch"),
    "frozen": ("hunt", "eat", "torch"), "navigation": ("hunt", "eat"),
    "mining": ("torch",), "mine_dev": ("torch",), "torch_control": ("torch",), "meal": ("eat",), "day": ("survive_day",),
}
STAGES = (
    "explore32", "log", "wooden_sword", "found_prey", "aimed_attack",
    "hit_with_health_loss", "meat", "hold_meat", "meal", "wooden_pickaxe",
    "cobblestone", "coal", "torch", "placed_torch", "brighter_after_placement",
    "start_shaft", "depth3", "roof_at_three",
)


def main():
    rows = []
    sample_index = ROOT.parents[2] / "runs/demo/route3_fresh/samples.jsonl"
    demo_seeds = {json.loads(line)["seed"] for line in sample_index.read_text().splitlines()}
    assert demo_seeds.isdisjoint((*SEEDS["frozen"], *SEEDS["navigation"], *SEEDS["meal"], *SEEDS["day"]))
    frozen_hashes = {
        "day": "56ff56973472311cb4f20c956f1ff15962b58a045442ba23efd650abb52c6cce",
        "frozen": "4c204da449c6848a6597f4b35b0e56efc05c55bee5841f57308a70edc83eef47",
        "navigation": "ab800810d10cd99298523e6352dd26c8b4c2a0623b89e473c7e1e827c878c715",
        "meal": "18bff3f3633760fcc7941c0518819b9ecef86fdaa7a5fa43c66771ed23c757b2",
    }
    frozen_hashes["torch_control"] = frozen_hashes["frozen"]
    frozen_hashes["mining"] = frozen_hashes["mine_dev"] = "b5dfc569141407bd189fa6c87ffa086af6ce0c669edaf6f65c615d539bb27b5c"
    for group, seeds in SEEDS.items():
        versions = set()
        for seed in seeds:
            assert seed not in EVAL_SEEDS
            for task in TASKS[group]:
                goal = TASK_EVENT[task]
                path = ROOT / group / f"{task}_{seed}.npz"
                with np.load(path, allow_pickle=False) as f:
                    metadata = json.loads(str(f["meta"]))
                    episode = metadata["episode"]
                    trace = metadata["trace"]
                    assert len(f["frames"]) == len(trace) == episode["decisions"] + 1
                assert episode["seed"] == seed and episode["task"] == task
                assert trace[0]["ticks"] == 0 and trace[-1]["ticks"] == episode["survival_steps"]
                events, _, _ = stages(trace)
                versions.add(episode["teacher_sha256"])
                if group in frozen_hashes:
                    assert episode["teacher_sha256"] == frozen_hashes[group]
                travel = sum(math.hypot(b["x"] - a["x"], b["z"] - a["z"]) for a, b in zip(trace, trace[1:]))
                rows.append({
                    "group": group, "seed": seed, "task": task, "confirmed": int(goal in events),
                    "course_success": int(episode["success"]), "ticks": episode["survival_steps"],
                    **{s: events[s]["tick"] if s in events else "" for s in STAGES},
                    "max_radius": round(max(r["dist"] for r in trace), 1), "travel": round(travel, 1),
                    "death": episode["death_cause"] or "", "teacher_sha256": episode["teacher_sha256"],
                    "replay": path.relative_to(ROOT).as_posix(),
                    "replay_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
        assert len(versions) == 1, (group, versions)
    with (ROOT / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group in SEEDS:
        for task in TASK_EVENT:
            sample = [r for r in rows if r["group"] == group and r["task"] == task]
            if sample:
                print(group, task, sum(r["confirmed"] for r in sample), "/", len(sample))


if __name__ == "__main__":
    main()
