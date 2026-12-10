"""Cross-check the published Phase 0 sample, selected core chains and policy support."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from evidence.agent2.phase0.common import HERE, OUT, ROOT, VOCAB, dry, hit, replay, rows
from mc_rl.macros import MACROS
from runs.bc.phase0_manager.reference import CONFIG, PHASES, decide


@lru_cache(maxsize=5)
def trace(relative_path):
    return replay(ROOT / relative_path)[0]


def evidence(row, name):
    return "event:" + name in row["evidence"]


def check_sample(windows, trajectories, labels):
    sample = json.loads((HERE / "sample_window.json").read_text(encoding="utf-8"))
    window = windows[sample["window"]["path"]]
    trajectory = trajectories[window["trajectory_id"]]
    records = labels[window["path"]]
    assert window == sample["window"] and trajectory == sample["trajectory"]
    assert records == sample["annotations"] and len(records) == 31
    observed = trace(trajectory["replay_path"])
    with np.load(ROOT / window["path"], allow_pickle=False) as data:
        for row, ann in enumerate(records):
            i = window["start"] + row
            action = ann["expert_action"]
            assert (ann["row"], ann["step"], action) == (row, i, data["labels"][row])
            assert data["mask"][row, action]
            pre, post = observed[i:i + 2]
            assert (pre["ticks"], post["ticks"], post["macro"]) == (
                ann["tick_before"], ann["tick_after"], MACROS[action],
            )
            assert ann["failure"] is not True
            print(f"sample row={row:02} step={i:02} ticks={pre['ticks']:g}->{post['ticks']:g} "
                  f"action={action:02}:{MACROS[action]} {ann['skill_id']}/{ann['phase_id']} "
                  f"progress={ann['progress']} success={ann['success']}")
    assert len({a["skill_id"] for a in records}) >= 3
    assert any(a["progress"] is True for a in records) and any(a["progress"] is None for a in records)
    print("sample", window["path"], "sha256", window["sha256"])


def check_chains(windows, labels):
    chains = rows(HERE / "chains.jsonl")
    # These are all source boundaries. A combined hit/loot action retains strike intent.
    selected = {
        "hunting_find_track_strike_pickup": {2600, 2601, 2605},
        "meat_source_full_to_actual_meal": {2600, 2603, 2604, 3317, 2611, 3102, 3412},
        "leave_water_then_resource": {3131, 3972, 3965},
        "actual_seal": {3926, 3142},
        "materials_make_place_table": {3100, 3920},
    }
    found = defaultdict(set)
    for chain in chains:
        kind, seed = chain["chain"], chain["seed"]
        if seed not in selected.get(kind, ()):
            continue
        if kind == "materials_make_place_table" and not (
            Path(chain["window_path"]).name.startswith(("craft_3100_", "survive_day_3920_"))
        ):
            continue
        if kind == "leave_water_then_resource" and seed == 3972 and not chain["replay_path"].endswith("_water.npz"):
            continue
        a, b = chain["start"], chain["stop"]
        path = chain["window_path"]
        assert windows[path]["start"] <= a < b <= windows[path]["stop"]
        segment = {row["step"]: row for row in labels[path] if a <= row["step"] < b}
        assert list(segment) == list(range(a, b))
        t = trace(chain["replay_path"])
        if kind == "hunting_find_track_strike_pickup":
            track, strike = chain["track"], chain["hit"]
            assert any(r["phase_id"] == "find" for i, r in segment.items() if i < track)
            assert segment[track]["phase_id"] in ("track", "approach")
            assert track < strike and segment[strike]["phase_id"] == "strike" and hit(t[strike], t[strike + 1])
            assert any(t[i + 1]["meat"] > t[i]["meat"] for i in range(strike, b))
        elif kind == "meat_source_full_to_actual_meal":
            full, edible = chain["full"], chain["edible"]
            assert t[a + 1]["meat"] > t[a]["meat"] and a < full <= edible < b
            assert t[full]["food"] == 20 and t[full]["meat"] > 0
            assert t[b]["macro"] == "eat" and t[b]["meat"] < t[b - 1]["meat"]
            assert t[b]["food"] > t[b - 1]["food"] and evidence(segment[b - 1], "actual_meal")
        elif kind == "leave_water_then_resource":
            exit_steps = [i for i in segment if evidence(segment[i], "left_water")]
            assert exit_steps and dry(t[exit_steps[0] + 1])
            assert any(r.get("foot") == 7 for r in t[a:exit_steps[0] + 1])
            assert t[b]["log"] > t[exit_steps[0] + 1]["log"]
        elif kind == "actual_seal":
            assert t[b - 1]["shaft"] == 3 and t[b]["macro"] == "seal_above"
            assert t[b - 1]["overhead"][0] == 1 and t[b]["overhead"][0] not in (0, 1, 7, 8)
            assert t[b]["dirt"] < t[b - 1]["dirt"] or t[b]["cobblestone"] < t[b - 1]["cobblestone"]
            if seed == 3142:
                failed = [i for i in range(a, b - 1) if t[i + 1]["macro"] == "seal_above"]
                assert failed and all(t[i + 1]["overhead"][0] == 1 for i in failed)
                print("negative control: open roof after failed placement", seed, failed)
        elif kind == "materials_make_place_table":
            seq = [r["macro"] for r in t[a + 1:b + 1]]
            assert "craft_planks" in seq and "craft_table" in seq
            assert t[b]["macro"] == "place_table" and t[b]["crafting_table"] < t[b - 1]["crafting_table"]
            if seed == 3920:
                assert t[b + 1]["wooden_sword"] > t[b]["wooden_sword"]
                assert t[b + 2]["wooden_pickaxe"] > t[b + 1]["wooden_pickaxe"]
        found[kind].add(seed)
        print("chain", chain["split"], kind, seed, f"[{a},{b})", f"{t[a]['ticks']:g}->{t[b]['ticks']:g}")
    assert dict(found) == selected


def check_night(windows, trajectories, labels):
    for split, seed in (("train", 3101), ("validation", 3142)):
        for w in windows.values():
            tr = trajectories[w["trajectory_id"]]
            if (w["split"], tr["seed"], tr["task"]) != (split, seed, "survive_day"):
                continue
            seq = [a for a in labels[w["path"]] if a["phase_id"] == "hold_night"
                   and a["tick_before"] >= CONFIG["night"] and a["tick_after"] <= CONFIG["night"] + 120]
            if not seq:
                continue
            t = trace(tr["replay_path"])
            i, j = seq[0]["step"], seq[-1]["step"] + 1
            assert len(seq) == j - i and t[j]["ticks"] - t[i]["ticks"] >= CONFIG["safe_ticks"]
            assert all(r["life"] == t[i]["life"] and r["sky"] == 0 and r.get("sealed", 0) > 0 for r in t[i:j + 1])
            print("night", split, seed, f"[{i},{j})", f"{t[i]['ticks']:g}->{t[j]['ticks']:g}")
            break
        else:
            raise AssertionError(f"missing bounded overnight segment for {split}")


def check_standard_water_bridge(windows, trajectories):
    window = next(w for w in windows.values() if Path(w["path"]).name == "survive_day_3972_07fa0d99ea94_0_16.npz")
    tr = trajectories[window["trajectory_id"]]
    observed = trace(tr["replay_path"])
    fields = ("life", "air", "food", "hand", "sun", "light", "pitch", "log", "planks",
              "stick", "meat", "crafting_table", "wooden_pickaxe", "wooden_sword",
              "dirt", "cobblestone", "coal", "torch")
    expected = {
        16: ("restore_air", "air_recover", True, None),
        24: ("leave_water", "water_evidence_pending", None, None),
        96: ("leave_water", "water_evidence_pending", None, None),
    }
    memory = None
    with np.load(ROOT / window["path"], allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("pov", "vec", "mask", "labels")}
        for i in range(window["stop"]):
            row = observed[i]
            state = {key: row[key] for key in fields}
            state.update(sky=bool(row["sky"]), pos=[row["x"], row["y"], row["z"]])
            tick = int(row["ticks"])
            decision, memory = decide({
                "episode": tr["trajectory_id"], "clock": "measured", "tick": tick, "task": tr["task"],
                "state": state, "obs": {key: arrays[key][i] for key in ("pov", "vec", "mask")},
                "last_macro": MACROS[arrays["labels"][i - 1]] if i else None,
            }, memory)
            if tick in expected:
                output = (decision.phase_id, decision.reason, memory.outcome["progress"], memory.outcome["success"])
                assert output == expected.pop(tick)
                print("standard-only water replay", tick, output)
    assert not expected


def print_support(windows, labels):
    tracked = {("food", "prepare"), ("food", "equip"), ("food", "consume"), ("hunting", "find")}
    support = defaultdict(Counter)
    distribution = defaultdict(Counter)
    worlds = defaultdict(set)
    for path, window in windows.items():
        split = window["split"]
        worlds[split].update(a["world_id"] for a in labels[path])
        with np.load(ROOT / path, allow_pickle=False) as data:
            food = np.rint(data["vec"][:, 1] * 20).astype(int)
        for row, a in enumerate(labels[path]):
            pair = (a["skill_id"], a["phase_id"])
            assert a["schema_version"] == CONFIG["schema_version"] and a["phase_id"] in PHASES[pair[0]]
            distribution[split][pair] += 1
            if pair in tracked:
                support[split, pair][int(food[row])] += 1
    assert worlds["train"].isdisjoint(worlds["validation"])
    for split, dist in sorted(distribution.items()):
        print(split, "windows", sum(w["split"] == split for w in windows.values()),
              "annotations", sum(dist.values()), "worlds", len(worlds[split]))
        print("unrepresented phases", split, [f"{sk}/{ph}" for sk, ps in PHASES.items()
                                                for ph in ps if dist[sk, ph] == 0])
        print("hold_night rows", split, dist["survival", "hold_night"])
    for (split, pair), freq in sorted(support.items()):
        print(split, "/".join(pair), "pre_food", dict(sorted(freq.items())))


def main():
    assert {skill: tuple(values.split()) for skill, values in VOCAB.items()} == PHASES
    windows = {w["path"]: w for w in rows(OUT / "windows.jsonl")}
    trajectories = {t["trajectory_id"]: t for t in rows(OUT / "trajectories.jsonl")}
    labels = defaultdict(list)
    for a in rows(OUT / "annotations.jsonl"):
        labels[a["path"]].append(a)
    check_sample(windows, trajectories, labels)
    check_chains(windows, labels)
    check_night(windows, trajectories, labels)
    check_standard_water_bridge(windows, trajectories)
    print_support(windows, labels)


if __name__ == "__main__":
    main()
