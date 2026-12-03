"""Verify real stage transitions and export non-overlapping imitation examples."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.imitation import load_demos
from scripts.agent2_collect_v4 import DATA, EVIDENCE, ROOT, LESSON_SEEDS
from scripts.agent2_foraging_stages import verify

# Fixed before reviewing outcomes. Every task and slice from a world stays together.
VALIDATION = {2602, 2605, 2608, 2611, 2702, 2705, 2708, 2711}
ANIMALS = ("Cow", "Pig")


def prey(row):
    return {
        e["id"]: e
        for e in row.get("targets", [])
        if e["name"] in ANIMALS and e.get("id") and e.get("life", 0) > 0
    }


def target_of_attack(row):
    ray = row.get("ray") or ""
    candidates = prey(row)
    if not ray.startswith(("entity:Cow@", "entity:Pig@")):
        return None
    kind = ray.split("@")[0].split(":")[1]
    depth = float(ray.split("@")[1])
    yaw, pitch = (math.radians(row[k]) for k in ("yaw", "pitch"))
    direction = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch))
    x, y, z = (a * depth for a in direction)
    # The ray hits an animal surface. Select an unambiguous matching body at that point.
    close = [
        k
        for k, e in candidates.items()
        if e["name"] == kind
        and abs(e["dx"] - x) < 0.75
        and abs(e["dz"] - z) < 0.75
        and e["dy"] - 0.3 <= y + 1.62 <= e["dy"] + (1.8 if kind == "Cow" else 1.3)
    ]
    return close[0] if len(close) == 1 else None


def animal_events(trace):
    found = hit = pickup = equipped = full = edible = meal = None
    reacquired = []
    last = {}
    tried = {}
    attack_count = 0
    for i, row in enumerate(trace):
        seen = prey(row)
        if found is None and (seen or row.get("distant_animals")):
            found = i
        for ident in seen:
            if (
                pickup is None
                and row["meat"] == 0
                and ident in last
                and last[ident] < i - 1
                and row["ticks"] - trace[last[ident] + 1]["ticks"] >= 24
            ):
                attempted = tried.get(ident)
                directed = attempted is not None and last[ident] < attempted < i
                reacquired.append(
                    dict(
                        animal=ident,
                        last_seen=last[ident],
                        lost=last[ident] + 1,
                        found_again=i,
                        return_index=attempted if directed else None,
                    )
                )
            last[ident] = i
        if (
            i > 0
            and trace[i - 1]["hand"] == "wooden_sword"
            and row["meat"] == 0
            and row.get("search_phase") in ("return_to_sighting", "sweep_last_sighting")
            and row.get("missing_id") not in seen
        ):
            ident = row.get("missing_id")
            if ident and (ident not in tried or tried[ident] <= last.get(ident, -1)):
                tried[ident] = i
        if not i:
            continue
        before = trace[i - 1]
        if row["macro"] == "attack":
            attack_count += 1
            ident = target_of_attack(before)
            after = next((e for e in row.get("targets", []) if ident and e.get("id") == ident), None)
            if (
                hit is None
                and before["hand"] == "wooden_sword"
                and after
                and after["life"] < prey(before)[ident]["life"]
            ):
                hit = i
        if pickup is None and row["meat"] > before["meat"]:
            pickup = i
        if equipped is None and row["hand"] in MEAT_ITEMS and row["meat"] > 0:
            equipped = i
        if full is None and row["hand"] in MEAT_ITEMS and row["meat"] > 0 and row["food"] >= 20:
            full = i
        if edible is None and row["hand"] in MEAT_ITEMS and row["meat"] > 0 and row["food"] < 20:
            edible = i
        if (
            meal is None
            and before["hand"] in MEAT_ITEMS
            and row["macro"] == "eat"
            and row["meat"] < before["meat"]
            and row["food"] > before["food"]
        ):
            meal = i
    return dict(
        found=found,
        hit=hit,
        pickup=pickup,
        equipped=equipped,
        full=full,
        edible=edible,
        meal=meal,
        attack_count=attack_count,
        reacquired=reacquired,
    )


def bench_events(trace):
    place = away = wood = sticks = back = tool = None
    for i in range(1, len(trace)):
        a, b = trace[i - 1 : i + 1]
        if place is None:
            if (
                b["macro"] == "place_table"
                and b["crafting_table"] < a["crafting_table"]
                and b.get("table_pos")
                and b["planks"] < 2
                and b["stick"] == 0
            ):
                place = i
            continue
        if not b["table_near"] and away is None:
            away = i
        if away is not None and wood is None and b["log"] > a["log"]:
            wood = i
        if (
            wood is not None
            and sticks is None
            and b["macro"] == "craft_stick"
            and b["stick"] > a["stick"]
        ):
            sticks = i
        if (
            away is not None
            and sticks is not None
            and back is None
            and not a["table_near"]
            and b["table_near"]
            and b["table_pos"] == trace[place]["table_pos"]
        ):
            back = i
        if (
            sticks is not None
            and back is not None
            and tool is None
            and b["table_near"]
            and b["table_pos"] == trace[place]["table_pos"]
            and any(
                b["macro"] == macro and b[item] > a[item]
                for macro, item in (
                    ("craft_sword", "wooden_sword"),
                    ("craft_pickaxe", "wooden_pickaxe"),
                )
            )
        ):
            tool = i
    return dict(place=place, away=away, wood=wood, sticks=sticks, back=back, tool=tool)


def review(path):
    task, seed = path.stem.split("_")
    seed = int(seed)
    r = verify(DATA, EVIDENCE / "replays", task, seed)
    with np.load(EVIDENCE / "replays" / (path.stem + ".npz"), allow_pickle=False) as f:
        trace = json.loads(str(f["meta"]))["trace"]
    a = animal_events(trace)
    b = bench_events(trace)
    tick = lambda i: None if i is None else int(trace[i]["ticks"])
    indices = {k: a[k] for k in ("found", "hit", "pickup", "equipped", "full", "edible", "meal")}
    indices.update({"bench_" + k: v for k, v in b.items()})
    events = {k: tick(v) for k, v in indices.items()}
    losses = [
        {**v, "lost_tick": tick(v["lost"]), "reacquired_tick": tick(v["found_again"])}
        for v in a["reacquired"]
    ]
    eligible = [v for v in a["reacquired"] if v["return_index"] is not None]
    full_recovery = (
        a["full"] is not None
        and a["edible"] is not None
        and a["meal"] is not None
        and a["full"] < a["edible"] < a["meal"]
    )
    assert task != "eat" or (a["meal"] is not None) == r["success"]
    assert task != "hunt" or (a["pickup"] is not None) == r["success"]
    assert (
        task != "tools"
        or b["tool"] is None
        or trace[b["tool"]]["table_pos"] == trace[b["place"]]["table_pos"]
    )
    labels = ["reacquisition"] if eligible else []
    if full_recovery:
        labels.append("full_to_meal")
    if b["tool"] is not None:
        labels.append("bench_resupply")
    start, stop = 0, r["decisions"]
    source = DATA / r["file"]
    file = source
    if seed in LESSON_SEEDS:
        # Never teach the scripted departure. Use only the genuine return decisions.
        begins = next(
            (i - 1 for i, row in enumerate(trace) if i and row.get("lesson_stage") == "return"), None
        )
        matches = [
            v
            for v in eligible
            if begins is not None
            and begins < v["return_index"] < v["found_again"]
            and trace[v["return_index"]].get("lesson_stage") == "return"
            and trace[v["found_again"]].get("lesson_id") == v["animal"]
        ]
        if matches:
            start = begins
            end = matches[0]["found_again"]
            stop = a["pickup"] if a["pickup"] is not None and a["pickup"] >= end else end
            stop = max(stop, start + 1)
        else:
            labels = []
            start = stop = 0
    if seed not in LESSON_SEEDS and not r["success"] and eligible:
        start = eligible[0]["return_index"] - 1
        stop = eligible[0]["found_again"]
    use = stop > start and (bool(labels) or (r["success"] and seed not in LESSON_SEEDS))
    if task == "tools":
        use = bool(b["tool"] is not None and r["success"])
    if task == "hunt" and use and a["pickup"] is not None and stop == r["decisions"]:
        stop = max(start + 1, a["pickup"])
    if use and (start > 0 or stop < r["decisions"]):
        file = DATA / "segments" / source.name
        file.parent.mkdir(exist_ok=True)
        with np.load(source, allow_pickle=False) as f:
            np.savez_compressed(file, **{k: f[k][start:stop] for k in f.files})
        with np.load(source, allow_pickle=False) as original, np.load(
            file, allow_pickle=False
        ) as clipped:
            assert all(np.array_equal(original[k][start:stop], clipped[k]) for k in original.files)
    split = "validation" if seed in VALIDATION else "train"
    metres = None
    if full_recovery:
        movement = trace[a["full"] : a["edible"] + 1]
        metres = round(
            sum(math.hypot(y["x"] - x["x"], y["z"] - x["z"]) for x, y in zip(movement, movement[1:])), 1
        )
    end_stage = "complete"
    if not r["success"]:
        if task == "tools":
            end_stage = next((f"missing_{k}" for k in b if b[k] is None), "missing_task_goal")
        elif a["pickup"] is not None:
            end_stage = (
                "meat_not_equipped"
                if a["equipped"] is None
                else "held_full" if a["edible"] is None else "edible_without_meal"
            )
        elif a["hit"] is not None:
            end_stage = "hit_without_pickup"
        elif a["found"] is not None:
            end_stage = "sighting_without_confirmed_hit"
        elif r["held_sword"]:
            end_stage = "armed_without_sighting"
        else:
            end_stage = "no_sword_or_sighting"
    return dict(
        task=task,
        seed=seed,
        cohort="lesson" if seed in LESSON_SEEDS else "natural",
        success=r["success"],
        died=r["died"],
        ticks=r["survival_steps"],
        decisions=r["decisions"],
        end_stage=end_stage,
        stages=events,
        stage_observation_indices=indices,
        attacks=a["attack_count"],
        reacquisitions=losses,
        recovery_skills=labels,
        metres_full_to_edible=metres,
        world_split=split,
        use=use,
        start=start,
        stop=stop,
        source=source.relative_to(ROOT).as_posix(),
        file=file.relative_to(ROOT).as_posix() if use else None,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(file.read_bytes()).hexdigest() if use else None,
    )


def main():
    rows = [review(path) for path in sorted(DATA.glob("*.json"))]
    (EVIDENCE / "episodes.jsonl").write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf8")
    )
    prior = set()
    for previous in ("demo_0_episodes.jsonl", "repair_v1/episodes.jsonl", "foraging_v3/episodes.jsonl"):
        records = (DATA.parent / previous).read_text(encoding="utf8").splitlines()
        prior.update(json.loads(line)["seed"] for line in records)
    seeds = {r["seed"] for r in rows}
    assert not seeds.intersection(prior)
    selected = [r for r in rows if r["use"]]
    assert len({r["sha256"] for r in selected}) == len(selected)
    assert not {r["seed"] for r in selected if r["world_split"] == "train"}.intersection(
        r["seed"] for r in selected if r["world_split"] == "validation"
    )
    # Match member 3's existing load_split(name, split) index without changing the trainer.
    index = [
        dict(
            path=r["file"],
            split=r["world_split"],
            seed=r["seed"],
            task=r["task"],
            sha256=r["sha256"],
            decisions=r["stop"] - r["start"],
            success=r["success"],
            skills=r["recovery_skills"],
            event_actions={
                event: i - 1 - r["start"]
                for event, i in r["stage_observation_indices"].items()
                if i is not None and r["start"] <= i - 1 < r["stop"]
            },
            returns=[
                dict(start=v["return_index"] - 1 - r["start"], stop=v["found_again"] - r["start"])
                for v in r["reacquisitions"]
                if v["return_index"] is not None
                and r["start"] <= v["return_index"] - 1 < v["found_again"] <= r["stop"]
            ],
        )
        for r in selected
    ]
    (DATA / "episodes.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in index).encode())
    flat = [
        dict(
            task=r["task"],
            seed=r["seed"],
            cohort=r["cohort"],
            success=r["success"],
            end_stage=r["end_stage"],
            died=r["died"],
            **r["stages"],
            attacks=r["attacks"],
            reacquisitions=len(r["reacquisitions"]),
            directed_returns=sum(v["return_index"] is not None for v in r["reacquisitions"]),
            recovery_skills=" ".join(r["recovery_skills"]),
            split=r["world_split"],
            selected=r["use"],
        )
        for r in rows
    ]
    with (EVIDENCE / "stages.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    for split in ("train", "validation"):
        keep = [r for r in rows if r["world_split"] == split and r["use"]]
        (DATA / (split + ".txt")).write_bytes("".join(r["file"] + "\n" for r in keep).encode())
        if keep:
            samples = load_demos([str(ROOT / r["file"]) for r in keep])
            assert len(samples["labels"]) == sum(r["stop"] - r["start"] for r in keep)
        print(
            split,
            len(keep),
            sum(r["stop"] - r["start"] for r in keep),
            Counter(k for r in keep for k in r["recovery_skills"]),
        )
    print("complete", len(rows))


if __name__ == "__main__":
    main()
