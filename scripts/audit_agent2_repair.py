"""Validate real teacher shards and export whole-episode split lists and counts."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mc_rl.features import task_of_vectors, vector_size
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX
from scripts.collect_agent2_repair import DATA, EVIDENCE, ROOT


def write_lines(path, lines):
    path.write_bytes(("\n".join(lines) + "\n").encode("utf8"))


def audit(holdout):
    reports = []
    counts = defaultdict(Counter)
    skills = defaultdict(list)
    split = {"train": [], "validation": [], "diagnostic": []}
    # Observed sustained no-progress sequences; retain them for failure analysis.
    reviewed = {"wood_1112": "41 chops without a log; stationary in front of leaves",
                "hunt_1118": "368 large turns and no meat",
                "hunt_1130": "275 large turns and no meat",
                "eat_1113": "repeated jump/turn cycle near (-263,276); no meat",
                "eat_1118": "323 large turns without a pickup"}
    for path in sorted(DATA.glob("*.npz")):
        ep = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        with np.load(path, allow_pickle=False) as raw:
            assert set(raw.files) == {"vec", "pov", "mask", "labels"}
            assert raw["vec"].shape == (ep["decisions"], vector_size())
            assert raw["mask"].shape == (ep["decisions"], len(MACROS))
        batch = load_demos([str(path)])
        y = batch["labels"]
        n = ep["decisions"]
        assert n == ep["stop"] and ep["start"] == 0 and ep["complete"]
        assert batch["pov"].shape == (n, 64, 64, 3) and batch["pov"].dtype == np.uint8
        assert batch["vec"].shape == (n, vector_size()) and np.isfinite(batch["vec"]).all()
        assert (task_of_vectors(batch["vec"]) == TASK_INDEX[ep["task"]]).all()
        assert batch["mask"].shape == (n, len(MACROS)) and y.shape == (n,)
        assert np.issubdtype(y.dtype, np.integer) and ((0 <= y) & (y < len(MACROS))).all()
        assert batch["mask"][np.arange(n), y].all()
        with np.load(EVIDENCE / "replays" / path.name) as replay:
            meta = json.loads(str(replay["meta"]))
            trace = meta["trace"]
            assert meta["seed"] == ep["seed"] and len(trace) == n + 1
            assert all(ep[k] == v for k, v in meta["episode"].items())
            assert np.array_equal(batch["pov"], replay["frames"][:-1])
            assert [MACROS[i] for i in y] == [r["macro"] for r in trace[1:]]
            assert ep["survival_steps"] == trace[-1]["ticks"]
            facts = {}
            for before, after in zip(trace, trace[1:]):
                for item in ("log", "planks", "stick", "crafting_table", "wooden_sword", "wooden_pickaxe", "meat"):
                    if after[item] > before[item]:
                        facts.setdefault(item, int(after["ticks"]))
                if after["macro"] == "place_table" and after["crafting_table"] < before["crafting_table"]:
                    facts.setdefault("table_placed", int(after["ticks"]))
                if after["hand"] in ("porkchop", "beef"):
                    facts.setdefault("hold_meat", int(after["ticks"]))
                if after["hand"] == "wooden_sword":
                    facts.setdefault("hold_sword", int(after["ticks"]))
                if after["macro"] == "eat" and after["meat"] < before["meat"] and after["food"] > before["food"]:
                    facts.setdefault("ate", int(after["ticks"]))
            for fact in facts:
                skills[fact].append(ep["seed"])
        counts[ep["task"]].update(MACROS[i] for i in y)
        part = "validation" if ep["seed"] in holdout else "train"
        if path.stem.endswith("_r3"):
            reviewed[path.stem] = "discarded terrain-routing experiment; inspect the replay separately"
        if path.stem in reviewed:
            part = "diagnostic"
        split[part].append(path.relative_to(ROOT).as_posix())
        early = ep["seed"] in (1112, 1118, 1130)
        middle = ep["seed"] in (1113, 1124) or (1150 <= ep["seed"] <= 1165 and ep["task"] == "eat")
        revision = "a22b0fa" if early else "bcda65d" if middle else "7425608"
        if "_r" in path.stem:
            revision = "7425608"
        if path.stem.endswith("_r3"):
            revision = "3356c9f"
        reports.append(dict(ep, split=part, confirmed_first_tick=facts, teacher_revision=revision,
                            exclusion_reason=reviewed.get(path.stem)))
    assert all(split.values())
    for part, paths in split.items():
        write_lines(DATA / (part + ".txt"), paths)
    write_lines(DATA / "episodes.jsonl", [json.dumps(ep, ensure_ascii=False) for ep in reports])
    with (EVIDENCE / "actions.csv").open("w", encoding="utf8", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["task", "total", *MACROS])
        for task, count in sorted(counts.items()):
            writer.writerow([task, sum(count.values()), *(count[m] for m in MACROS)])
    print("episodes / decisions / successes", len(reports),sum(e["decisions"] for e in reports),sum(e["success"] for e in reports))
    for task in counts:
        eps = [e for e in reports if e["task"] == task]
        print(task, sum(e["decisions"] for e in eps), [e["seed"] for e in eps if e["success"]], [e["seed"] for e in eps if not e["success"]])
    print("confirmed (episodes, seeds):", {k:(len(v),sorted(set(v))) for k,v in skills.items()})
    print("action attempts:",dict(sum(counts.values(), Counter())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=int, nargs="+", required=True)
    audit(set(parser.parse_args().holdout))
