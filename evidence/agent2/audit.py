"""Verify each standard observation/label against its real replay. Run from the repo root."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from mc_rl.features import MEAT_ITEMS, task_of_vectors, vector_size
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX
from evidence.agent2.collect import DATA, EVIDENCE, ROOT


def stages(trace):
    events = {}

    def mark(k, row, index):
        events.setdefault(k, {"tick": int(row["ticks"]), "observation": index})

    deep = []
    returns = []
    missed = None
    last_seen = None
    away = False
    wood_away = False
    home = None
    for i, r in enumerate(trace):
        a = trace[max(0, i - 1)]
        macro = r["macro"]
        visible = any(x["name"] in ("Cow", "Pig") for x in r["targets"])
        if visible:
            mark("found_prey", r, i)
            if missed is not None and r["ticks"] - missed >= 24:
                returns.append([missed, int(r["ticks"])])
            missed = None
            last_seen = i
        elif last_seen is not None and missed is None:
            missed = int(r["ticks"])
        for item in (
            "log",
            "planks",
            "stick",
            "crafting_table",
            "wooden_sword",
            "wooden_pickaxe",
            "meat",
            "cobblestone",
            "coal",
            "torch",
        ):
            if r[item] > a[item]:
                mark(item, r, i)
        if r["hand"] in ("wooden_sword", "wooden_pickaxe"):
            mark("hold_tool", r, i)
        if r["dist"] >= 32:
            mark("explore32", r, i)
        if macro == "place_table" and a["crafting_table"] > r["crafting_table"]:
            mark("place_table", r, i)
            home = r.get("table_pos")
        if home and not r["table_near"]:
            away = True
            if r["log"] > a["log"]:
                wood_away = True
        if away and wood_away and not a["table_near"] and r["table_near"] and home == r["table_pos"]:
            mark("return_with_wood", r, i)
        if macro == "attack" and (a.get("ray") or "").startswith(("entity:Cow@", "entity:Pig@")):
            mark("aimed_attack", r, i)
            species, distance = a["ray"][7:].split("@")
            reach = float(distance)
            yaw, pitch = math.radians(a["yaw"]), math.radians(a["pitch"])
            hx = a["x"] - math.sin(yaw) * math.cos(pitch) * reach
            hz = a["z"] + math.cos(yaw) * math.cos(pitch) * reach
            prior = {
                v["id"]: v["life"]
                for v in a.get("livestock", [])
                if "x" in v and v["name"] == species and abs(v["x"] - hx) < 0.75 and abs(v["z"] - hz) < 0.75
            }
            if (
                reach <= 3.2
                and len(prior) == 1
                and any(v["id"] in prior and v["life"] < prior[v["id"]] for v in r.get("livestock", []))
            ):
                mark("hit_with_health_loss", r, i)
        if r["hand"] in MEAT_ITEMS:
            mark("hold_meat", r, i)
            if r["food"] == 20:
                mark("hold_full", r, i)
            else:
                mark("hold_edible", r, i)
        if macro == "eat" and r["meat"] < a["meat"] and r["food"] > a["food"]:
            mark("meal", r, i)
            if r["meat"] >= 1:
                mark("meal_with_reserve", r, i)
        if r["wooden_sword"] and r["wooden_pickaxe"] and r["log"] >= 3:
            mark("tools_and_three_logs", r, i)
        if macro == "dig_down" and r["shaft"] is not None:
            if "start_shaft" not in events:
                mark("start_shaft", a, i - 1)
            deep.append(r["shaft"])
            if 2.95 <= r["shaft"] <= 3.05:
                mark("depth3", r, i)
        if (
            macro == "seal_above"
            and r["sealed"] > a["sealed"]
            and r["sky"] < 0.5
            and r["shaft"] is not None
        ):
            mark("roof", r, i)
            if any(x == 1 and y in (4, 5) for x, y in zip(a.get("overhead", []), r.get("overhead", []))):
                mark("roof_block_above", r, i)
            if 2.95 <= r["shaft"] <= 3.05:
                mark("roof_at_three", r, i)
        if macro == "place_torch" and r["torch"] < a["torch"]:
            mark("placed_torch", r, i)
            if r["light"] > a["light"]:
                mark("brighter_after_placement", r, i)
    return events, returns, max(deep) if deep else None


def recovery_windows(trace):
    """Action i connects observations i and i+1. Boundaries below index actions."""
    windows = []
    absent = last_tree = lost_tree = full = table = wood = stick = left = back = None
    water = seal_try = two = None
    for i, (a, b) in enumerate(zip(trace, trace[1:])):
        act = b["macro"]

        def record(kind, start):
            windows.append(
                dict(
                    skill=kind,
                    start=start,
                    stop=i + 1,
                    from_tick=int(trace[start]["ticks"]),
                    to_tick=int(b["ticks"]),
                )
            )

        visible = lambda row: any(x["name"] in ("Cow", "Pig") for x in row["targets"])
        if visible(a) and not visible(b):
            absent = i
        if absent is not None and visible(b):
            if b["ticks"] - trace[absent + 1]["ticks"] >= 24:
                record("prey_visible_again", absent)
            absent = None
        if a["nearest_log"] is not None and b["nearest_log"] is None:
            lost_tree = i
        if lost_tree is not None and b["nearest_log"] is not None:
            if b["ticks"] - trace[lost_tree + 1]["ticks"] >= 24:
                last_tree = lost_tree
            lost_tree = None
        if last_tree is not None and b["log"] > a["log"]:
            record("refind_tree_and_collect", last_tree)
            last_tree = None
        if a["hand"] in MEAT_ITEMS and a["food"] == 20 and full is None:
            full = i
        if b["hand"] not in MEAT_ITEMS and act != "eat":
            full = None
        if act == "eat" and full is not None and b["meat"] < a["meat"] and b["food"] > a["food"]:
            record("full_to_actual_meal", full)
            full = None
        if act == "place_table" and b["crafting_table"] < a["crafting_table"] and b["planks"] < 4:
            table = i
            wood = stick = left = back = None
        if table is not None:
            if not b["table_near"]:
                left = i
            if left is not None and b["log"] > a["log"]:
                wood = i
            if wood is not None and b["stick"] > a["stick"]:
                stick = i
            if stick is not None and not a["table_near"] and b["table_near"]:
                back = i
            if back is not None and (
                b["wooden_sword"] > a["wooden_sword"] or b["wooden_pickaxe"] > a["wooden_pickaxe"]
            ):
                record("resupply_and_return_to_table", table)
                table = None
        if (a.get("ray") or "").startswith("block:water@") and act.startswith("turn") and a["air"] >= 290:
            water = i
        if water is not None:
            first = trace[water]
            if b["air"] < 290 or b["ticks"] - first["ticks"] > 200:
                water = None
            elif math.hypot(b["x"] - first["x"], b["z"] - first["z"]) >= 3:
                record("turn_from_visible_water_and_move", water)
                water = None
        if a.get("shaft") is not None and 1.95 <= a["shaft"] <= 2.05 and act == "dig_down":
            two = i
        if act == "seal_above":
            if b["sealed"] == a["sealed"]:
                if seal_try is None:
                    seal_try = i
            elif b["sky"] < 0.5 and b.get("shaft") is not None and 2.95 <= b["shaft"] <= 3.05:
                if two is not None:
                    record("two_to_three_and_roof", two)
                if seal_try is not None:
                    record("retry_roof_at_three", seal_try)
                two = seal_try = None
    return windows


def review(marker):
    ep = json.loads(marker.read_text(encoding="utf8"))
    source = marker.with_suffix(".npz")
    replay = EVIDENCE / "replays" / source.name
    with np.load(replay) as f:
        meta = json.loads(str(f["meta"]))
        trace = meta["trace"]
        with np.load(source) as d:
            labels = d["labels"]
            n = len(labels)
            assert set(d.files) == {"pov", "vec", "mask", "labels"}
            assert d["pov"].shape == (n, 64, 64, 3) and d["pov"].dtype == np.uint8
            assert d["vec"].shape == (n, vector_size()) and np.isfinite(d["vec"]).all()
            assert d["mask"].shape == (n, len(MACROS)) and d["mask"][np.arange(n), labels].all()
            assert (task_of_vectors(d["vec"]) == TASK_INDEX[ep["task"]]).all()
            assert np.array_equal(f["frames"][:-1], d["pov"])
            assert [MACROS[i] for i in labels] == [r["macro"] for r in trace[1:]]
    assert ep == meta["episode"] and n == ep["decisions"] == len(trace) - 1
    events, returns, depth = stages(trace)
    return dict(
        task=ep["task"],
        seed=ep["seed"],
        path=source.relative_to(ROOT).as_posix(),
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        replay=replay.relative_to(ROOT).as_posix(),
        decisions=n,
        success=ep["success"],
        survival_steps=ep["survival_steps"],
        death=ep["death_cause"],
        score=ep["score"],
        final_food=ep["food"],
        teacher_sha256=ep.get("teacher_sha256"),
        course_milestones=ep["milestones"],
        course_shaft_depth=ep["shaft_depth"],
        events=events,
        sightings_after_gap=returns,
        max_depth=depth,
        recovery=recovery_windows(trace),
        split="validation" if ep["seed"] % 10 == 2 else "train",
        actions=dict(Counter(r["macro"] for r in trace[1:])),
    )


def verified_subgoal(row):
    """End a short sample at an observed outcome from an otherwise excluded episode."""
    tasks = {
        "eat": ("hold_meat", "meat", "hit_with_health_loss"),
        "hunt": ("hit_with_health_loss",),
        "torch": ("torch", "coal", "cobblestone"),
    }
    for skill in tasks.get(row["task"], ()):
        event = row["events"].get(skill)
        if event is None:
            continue
        stop = event["observation"]
        if skill == "hold_meat" and "meat" not in row["events"]:
            continue
        return skill, max(0, stop - 24), stop
    return None


def main():
    rows = [review(p) for p in sorted(DATA.glob("*_[0-9]*.jsonl"))]
    for r in rows:
        # Never imitate an unfinished shaft just because the world timer expired.
        events = r["events"]
        r["selected"] = bool(r["success"])
        if r["task"] in ("shelter", "survive_day"):
            r["selected"] &= "roof_at_three" in events and (r["max_depth"] or 0) <= 3.05
        if r["task"] == "survive_day":
            r["selected"] &= 10800 <= events.get("start_shaft", {}).get("tick", -1) < 12000
        if r["task"] == "eat":
            r["selected"] &= "meal" in events
        if r["task"] == "torch":
            r["selected"] &= "placed_torch" in events
    # These first-person water-to-land transitions were reviewed frame by frame.
    water = {
        "f07a2cb651c42f02a5c68a26b6ac37adced87a989c690a37d52c9020ea6a21f4": (493, 502),
        "c0cdb98b84d3452711d6d92c9a1f71450263a8ecc13ab47b50ef1176fb68e0a0": (801, 814),
        "25202f6da967f69c000adf15fb21a1587405f0886b91d59714054f749714c96c": (286, 297),
    }
    samples = []
    for r in rows:
        source = ROOT / r["path"]
        clip = water.get(r["sha256"])
        if clip:
            start, stop = clip
            with np.load(ROOT / r["replay"]) as f:
                tr = json.loads(str(f["meta"]))["trace"]
            assert (
                tr[start + 1]["macro"].startswith("turn")
                and min(x["air"] for x in tr[start : stop + 1]) >= 290
            )
            assert math.hypot(tr[stop]["x"] - tr[start]["x"], tr[stop]["z"] - tr[start]["z"]) >= 3
            r["recovery"].append(
                dict(
                    skill="visible_water_to_land",
                    start=start,
                    stop=stop,
                    from_tick=int(tr[start]["ticks"]),
                    to_tick=int(tr[stop]["ticks"]),
                )
            )
        subgoal = verified_subgoal(r)
        if r["selected"]:
            skill = "complete"
            path, start, stop, actions = source, 0, r["decisions"], r["actions"]
        elif clip or subgoal:
            skill, start, stop = ("water", *clip) if clip else subgoal
            assert 0 <= start < stop <= r["decisions"]
            path = DATA / "segments" / (source.stem + "_" + skill + ".npz")
            path.parent.mkdir(exist_ok=True)
            with np.load(source) as original:
                np.savez_compressed(path, **{k: original[k][start:stop] for k in original.files})
                with np.load(path) as out:
                    assert all(np.array_equal(out[k], original[k][start:stop]) for k in out.files)
                    actions = Counter(MACROS[i] for i in out["labels"])
        else:
            continue
        samples.append(
            dict(
                path=path.relative_to(ROOT).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source=r["path"],
                selection=skill,
                start=start,
                stop=stop,
                decisions=stop - start,
                task=r["task"],
                seed=r["seed"],
                split=r["split"],
                actions=actions,
            )
        )
    (DATA / "samples.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in samples).encode())
    (DATA / "episodes.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    groups = {}
    for split in ("train", "validation"):
        keep = [r for r in samples if r["split"] == split]
        paths = [r["path"] for r in keep]
        (DATA / (split + ".txt")).write_bytes("".join(p + "\n" for p in paths).encode())
        groups[split] = {r["seed"] for r in keep}
        if paths:
            n = len(load_demos(paths)["labels"])
            assert n == sum(r["decisions"] for r in keep)
            print(split, len(paths), n, sorted(groups[split]))
    assert groups["train"].isdisjoint(groups["validation"])
    fields = sorted({k for r in rows for k in r["events"]})
    with (EVIDENCE / "stages.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["task", "seed", "split", "selected", "success", "ticks", "final_food", "death", "max_depth"]
            + fields
        )
        for r in rows:
            w.writerow(
                [
                    r[k]
                    for k in (
                        "task",
                        "seed",
                        "split",
                        "selected",
                        "success",
                        "survival_steps",
                        "final_food",
                        "death",
                        "max_depth",
                    )
                ]
                + [r["events"].get(k, {}).get("tick") for k in fields]
            )
    with (EVIDENCE / "recovery.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "split", "selected", "skill", "start", "stop", "from_tick", "to_tick"])
        for r in rows:
            for v in r["recovery"]:
                w.writerow(
                    [r["path"], r["split"], r["selected"]]
                    + [v[k] for k in ("skill", "start", "stop", "from_tick", "to_tick")]
                )
    with (EVIDENCE / "actions.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["action", "train", "validation", "all"])
        for k in MACROS:
            w.writerow(
                [k]
                + [
                    sum(
                        r["actions"].get(k, 0)
                        for r in (rows if split == "all" else samples)
                        if split == "all" or r["split"] == split
                    )
                    for split in ("train", "validation", "all")
                ]
            )


if __name__ == "__main__":
    main()
