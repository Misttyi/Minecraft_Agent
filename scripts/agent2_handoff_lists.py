"""Build 3号's path lists from reviewed whole-episode records."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/agent2/foraging_v3"
DATA = ROOT / "runs/demo/foraging_v3"
VALIDATION_SEEDS = {1728, 1729, 1824, 1922, 2121}


def main():
    prior = set()
    for source in ("runs/demo/demo_0_episodes.jsonl", "runs/demo/repair_v1/episodes.jsonl"):
        prior.update(
            json.loads(line)["seed"] for line in (ROOT / source).read_text(encoding="utf8").splitlines()
        )
    paths = {key: [] for key in ("train", "validation", "diagnostic")}
    stats = {
        key: dict(episodes=0, decisions=0, confirmed_meals=0, tasks=Counter(), actions=Counter())
        for key in paths
    }
    seeds = {key: set() for key in paths}
    hashes = set()
    records = []
    for report in sorted(EVIDENCE.glob("*/episodes.jsonl")):
        for line in report.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            batch = r["batch"]
            seed = r["seed"]
            path = DATA / batch / r["file"]
            rel = path.relative_to(ROOT).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            group = "validation" if seed in VALIDATION_SEEDS else "train"
            reason = "verified_success"
            if "dev" in batch or seed in prior or not r["success"] or digest in hashes:
                group = "diagnostic"
                reason = (
                    "development"
                    if "dev" in batch
                    else (
                        "previous_seed"
                        if seed in prior
                        else "unsuccessful" if not r["success"] else "duplicate"
                    )
                )
            elif r["task"] == "hunt" and r["survival_steps"] - r["first_meat_tick"] > 640:
                group, reason = "diagnostic", "long_post_success_tail"
            if group != "diagnostic":
                hashes.add(digest)
            paths[group].append(rel)
            seeds[group].add(seed)
            with np.load(path, allow_pickle=False) as f:
                labels = f["labels"]
            st = stats[group]
            st["episodes"] += 1
            st["decisions"] += len(labels)
            st["confirmed_meals"] += int(r["confirmed_meal"])
            st["tasks"][r["task"]] += 1
            st["actions"].update(MACROS[int(i)] for i in labels)
            records.append(
                dict(
                    path=rel,
                    sha256=digest,
                    batch=batch,
                    seed=seed,
                    task=r["task"],
                    decisions=len(labels),
                    success=r["success"],
                    confirmed_meal=r["confirmed_meal"],
                    split=group,
                    reason=reason,
                )
            )
    assert not seeds["train"] & seeds["validation"]
    assert not prior & (seeds["train"] | seeds["validation"])
    for key, lst in paths.items():
        (DATA / (key + ".txt")).write_bytes(("\n".join(lst) + "\n").encode("utf8"))
        if key != "diagnostic":
            d = load_demos([str(ROOT / p) for p in lst])
            assert len(d["labels"]) == stats[key]["decisions"]
        stats[key]["seeds"] = sorted(seeds[key])
    (DATA / "episodes.jsonl").write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf8")
    )
    (EVIDENCE / "handoff_counts.json").write_bytes(
        (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    )
    for key, v in stats.items():
        print(key, v["episodes"], v["decisions"], v["confirmed_meals"], dict(v["tasks"]))


if __name__ == "__main__":
    main()
