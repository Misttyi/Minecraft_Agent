"""Describe where a real animal-course episode ended using the recorded game state."""

import json
import math

import numpy as np
from mc_rl.features import task_of_vectors, vector_size
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX


def animal_stages(path):
    with np.load(path, allow_pickle=False) as data:
        trace = json.loads(str(data["meta"]))["trace"]
    first = lambda rows: next((int(row["ticks"]) for row in rows), None)
    armed = [row for row in trace if row["hand"] == "wooden_sword"]
    sighted = [row for row in armed if any(e["name"] in ("Pig", "Cow") for e in row["targets"])]
    picked = first(row for row in trace if row["meat"] > 0)
    ate = first(
        b
        for a, b in zip(trace, trace[1:])
        if b["macro"] == "eat" and b["meat"] < a["meat"] and b["food"] > a["food"]
    )
    hungry = first(row for row in trace if row["meat"] > 0 and row["food"] < 20)
    metres = sum(
        math.hypot(b["x"] - a["x"], b["z"] - a["z"]) for a, b in zip(trace, trace[1:]) if a["meat"] > 0
    )
    stage = (
        "meal"
        if ate is not None
        else (
            "hungry_with_meat"
            if hungry is not None
            else (
                "meat_at_full_food"
                if picked is not None
                else (
                    "prey_in_range"
                    if sighted
                    else "sword_without_sighting" if armed else "sword_preparation"
                )
            )
        )
    )
    drops = first(
        row for row in trace if any(e["name"] in ("beef", "porkchop") for e in row["targets"])
    )
    recoveries = next((r["terrain_recovery"] for r in reversed(trace) if "terrain_recovery" in r), None)
    cells = {(math.floor(r["x"] / 16), math.floor(r["z"] / 16)) for r in armed}
    return dict(
        stage=stage,
        first_typed_drop_tick=drops,
        distinct_armed_chunks=len(cells),
        recovery_started_escaped_chops=recoveries,
        first_sword_tick=first(armed),
        first_sighting_while_armed_tick=first(sighted),
        first_meat_tick=picked,
        first_edible_tick=hungry,
        first_meal_tick=ate,
        metres_after_meat=round(metres, 1),
        attacks_while_armed=sum(row["macro"] == "attack" for row in armed),
    )


def verify(folder, evidence, task, seed):
    stem = f"{task}_{seed}"
    report = json.loads((folder / (stem + ".json")).read_text(encoding="utf8"))
    data = load_demos([str(folder / (stem + ".npz"))])
    labels = data["labels"]
    steps = len(labels)
    assert report["seed"] == seed and report["task"] == task and report["complete"]
    assert steps == report["stop"] == report["decisions"] and report["start"] == 0
    assert data["vec"].shape == (steps, vector_size()) and np.isfinite(data["vec"]).all()
    assert (task_of_vectors(data["vec"]) == TASK_INDEX[task]).all()
    assert ((labels >= 0) & (labels < len(MACROS))).all()
    assert data["mask"][np.arange(steps), labels].all()
    with np.load(evidence / (stem + ".npz"), allow_pickle=False) as replay:
        meta = json.loads(str(replay["meta"]))
        trace = meta["trace"]
        assert len(trace) == steps + 1 and trace[-1]["ticks"] == report["survival_steps"]
        assert meta["episode"]["success"] == report["success"] and meta["seed"] == seed
        assert np.array_equal(replay["frames"][:-1], data["pov"])
        assert [r["macro"] for r in trace[1:]] == [MACROS[i] for i in labels]
    saw_prey = any(r.get("nearest_animal") is not None for r in trace)
    has_sword = any(r["hand"] == "wooden_sword" for r in trace)
    got_meat = any(b["meat"] > a["meat"] for a, b in zip(trace, trace[1:]))
    ate = any(
        b["macro"] == "eat"
        and a["hand"] in ("beef", "porkchop")
        and b["food"] > a["food"]
        and b["meat"] < a["meat"]
        for a, b in zip(trace, trace[1:])
    )
    if task == "eat":
        assert ate == report["success"]
    if task == "hunt":
        assert got_meat == report["success"]
    return dict(
        report,
        batch=folder.name,
        saw_prey_or_drop=saw_prey,
        held_sword=has_sword,
        got_meat=got_meat,
        confirmed_meal=ate,
    )
