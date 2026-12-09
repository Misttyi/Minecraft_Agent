"""Audit observed outcomes. Build de-duplicated seed-isolated standard-input BC files."""

import json
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evidence.agent2.collect import ROOT
from evidence.agent2.table_lessons.build import face_cells
from evidence.agent2.transfer.build import read_rows, rel, runs, sha, write_jsonl
from mc_rl.features import task_of_vectors
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import EVAL_SEEDS

HERE = Path(__file__).resolve().parent
OUT = ROOT / "runs/demo/route3_dagger01_lessons"
PRIOR = ROOT / "runs/demo/route3_tables"


def dry(r):
    return r["foot"] == 1 and r["ground"] in (2, 4, 5, 6, 9) and r["air"] >= 300


def chop_then_gain(t, start, gains):
    return next(
        (
            g
            for g in gains
            if g > start
            and any(
                t[j]["macro"] == "chop" and t[j - 1]["sight"].get("type") in ("log", "log2")
                for j in range(start + 1, g + 1)
            )
        ),
        None,
    )


def shore_turn(t, frames, gains, setup):
    rgb = frames[:, 32:].astype(np.int16)
    water = (
        (rgb[:, :, :, 2] > 1.4 * rgb[:, :, :, 0] + 12) & (rgb[:, :, :, 2] > 1.18 * rgb[:, :, :, 1] + 5)
    ).mean(axis=(1, 2))
    for i in range(len(t) - 10):
        if water[i] < 0.12 or t[i]["water_distance"] is None or t[i]["water_distance"] > 6:
            continue
        for k in range(i + 4, min(i + 20, len(water))):
            after = chop_then_gain(t, k, [g for g in gains if g <= k + 90])
            if (
                after is None
                or set(range(i, after)) & setup
                or water[k] > 0.45 * water[i]
                or not all(r["air"] >= 300 and r["foot"] != 7 and r["ground"] != 7 for r in t[i : k + 1])
            ):
                continue
            moved = math.hypot(t[i]["x"] - t[k]["x"], t[i]["z"] - t[k]["z"])
            if moved >= 2 and any(r["macro"].startswith("turn") for r in t[i + 1 : k + 1]):
                return i, k, after
    return None


def audit(t, m, frames):
    end = len(t) - 1
    gains = [i for i in range(1, end + 1) if t[i]["log"] > t[i - 1]["log"]]
    first = gains[0] if gains else None
    setup = set(m["setup"])
    failed_swings = [
        i for i in sorted(setup) if t[i + 1]["macro"] == "attack" and t[i]["log"] == t[i + 1]["log"] == 0
    ]
    breaks = []
    for i in range(1, end + 1):
        if t[i]["macro"] != "chop":
            continue
        a, b = t[i - 1 : i + 1]
        ax, ay, az = (math.floor(b[k]) for k in ("x", "y", "z"))
        hit = face_cells(dict(sight=a["sight"], pitch=a["pitch"], yaw=a["yaw"])).get("hit_block")
        if (
            hit
            and a["sight"].get("type") in ("log", "log2")
            and hit in a["logs"]
            and hit not in b["logs"]
            and abs(hit[0] - ax) <= 10
            and abs(hit[2] - az) <= 10
            and -3 <= hit[1] - ay <= 5
        ):
            breaks.append(dict(row=i, blocks=[hit], ray=a["sight"]))
    cases = {}
    windows = []

    def case(name, ok, note, start=None, stop=None):
        cases[name] = dict(success=bool(ok), detail=note)
        if ok and start is not None:
            windows.append(
                dict(
                    skill=name,
                    start=start,
                    stop=stop,
                    from_tick=int(t[start]["ticks"]),
                    to_tick=int(t[stop]["ticks"]),
                )
            )

    if m["scenario"] in ("offset", "range", "obstacle"):
        k = failed_swings[-1] + 1 if failed_swings else 0
        hits = [
            b for b in breaks if first and k < b["row"] <= first and b["ray"].get("type") in ("log", "log2")
        ]
        adjusted = first and any(
            t[i]["macro"].startswith(("look", "turn", "forward", "back", "sprint"))
            for i in range(k + 1, first + 1)
        )
        sequence = bool(
            first
            and len(failed_swings) >= 2
            and failed_swings[-1] == failed_swings[-2] + 1
            and hits
            and adjusted
        )
        item_rows = [i for i in range(k, (first or k) + 1) if t[i]["items"] or t[i].get("items_during")]
        evidence = sequence and t[first]["log"] == 1 and bool(item_rows)
        case(
            "first_log",
            evidence,
            dict(
                swings=failed_swings,
                first=first,
                first_stock=t[first]["log"] if first else 0,
                aimed_breaks=[b["row"] for b in hits],
                item_rows=item_rows,
            ),
            max(0, failed_swings[0] - 2) if failed_swings else 0,
            first,
        )
        if sequence and t[first]["log"] > 1:
            a = max(0, failed_swings[0] - 2)
            windows.append(
                dict(
                    skill="bulk_first",
                    start=a,
                    stop=first,
                    from_tick=int(t[a]["ticks"]),
                    to_tick=int(t[first]["ticks"]),
                )
            )
    if first is not None and (not m.get("water_only") or first < end):
        craft = next(
            (
                i
                for i in range(first + 1, end + 1)
                if t[i]["macro"] == "craft_planks" and t[i]["planks"] > t[i - 1]["planks"]
            ),
            None,
        )
        before = [b for b in breaks if b["row"] <= first]
        after = [b for b in breaks if first < b["row"] < (craft or end + 1)]
        routes = []
        if before:
            origin = before[-1]["blocks"][0]
            for b in after:
                point = b["blocks"][0]
                horizontal = math.hypot(origin[0] - point[0], origin[2] - point[2])
                if horizontal == 0 or horizontal >= 4:
                    routes.append(
                        dict(
                            row=b["row"],
                            origin=origin,
                            target=point,
                            route="same_column" if horizontal == 0 else "different_column_4plus",
                        )
                    )
        case(
            "stockpile",
            bool(craft and t[first]["log"] == 1 and any(first < g < craft for g in gains)),
            dict(first=first, first_stock=t[first]["log"], first_craft=craft, routes=routes),
            max(0, first - 4),
            craft,
        )
    if m["scenario"] in ("water", "shore_entry") or any(r["foot"] == 7 and r["air"] < 295 for r in t):
        bank = m.get("start_bank")
        start = (end + 1 if bank is None else bank + 1) if m["scenario"] == "shore_entry" else 0
        low = next((i for i in range(start, end + 1) if t[i]["foot"] == 7 and t[i]["air"] < 295), None)
        land = next((i for i in range(low + 1, end + 1) if dry(t[i])), None) if low is not None else None
        wood = chop_then_gain(t, land, gains) if land is not None else None
        case(
            "swim_to_log",
            wood is not None,
            dict(
                low=low,
                land=land,
                wood=wood,
                starts_in_water=t[0]["foot"] == 7,
                dry_bank_before_entry=(
                    next((i for i in range(low - 1, -1, -1) if dry(t[i])), None) if low is not None else None
                ),
                min_air=min(r["air"] for r in t),
            ),
            max(0, min(setup or {low or 0}) - 2),
            wood,
        )
    shore = shore_turn(t, frames, gains, setup)
    if shore or any(r["water_distance"] is not None and r["water_distance"] <= 6 and dry(r) for r in t):
        case(
            "avoid_to_log",
            bool(shore),
            dict(window=shore),
            shore[0] if shore else None,
            shore[2] if shore else None,
        )
    attacks = m["attempts"]
    success = next(
        (
            a
            for a in attacks
            if a.get("new_table")
            and len(a["phases"]) == 3
            and a["phases"][0]["inventory"]["crafting_table"]
            == a["phases"][2]["inventory"]["crafting_table"] + 1
        ),
        None,
    )
    arrived = success["row"] + 1 if success else None
    stocks = [i for i, r in enumerate(t[:-1]) if r["planks"] == 8 and r["stick"] == r["crafting_table"] == 0]
    if first is not None and (not m.get("water_only") or first < end):
        craft_rows = []
        for action, key in (
            ("craft_planks", "planks"),
            ("craft_stick", "stick"),
            ("craft_table", "crafting_table"),
        ):
            lo = craft_rows[-1] + 1 if craft_rows else (stocks[0] + 1 if stocks else end + 1)
            k = next(
                (
                    i
                    for i in range(lo, (arrived or end) + 1)
                    if t[i]["macro"] == action and t[i][key] > t[i - 1][key]
                ),
                None,
            )
            if k is None:
                break
            craft_rows.append(k)
        case(
            "materials",
            arrived and len(craft_rows) == 3,
            dict(
                eight_rows=stocks,
                wood_at_eight=sorted(set(t[i]["log"] for i in stocks)),
                craft_rows=craft_rows,
                placed=arrived,
            ),
            max(0, stocks[0] - 6) if stocks else None,
            arrived,
        )
    if attacks or m["bank"] or m["scenario"] == "direct":
        first_try = attacks[0] if attacks else None
        first_ok = bool(first_try and success is first_try)
        name = "table_retry" if m["bank"] or first_try and not first_ok else "table_direct"
        changed = False
        if first_try and success and not first_ok:
            a, b = first_try["phases"][-1], success["phases"][0]
            changed = (
                math.dist(a["xyz"], b["xyz"]) >= 0.3 or abs((b["yaw"] - a["yaw"] + 180) % 360 - 180) >= 10
            )
        note = dict(
            first_try=first_try["row"] if first_try else None,
            attempts=len(attacks),
            first_ok=first_ok,
            changed=changed,
        )
        case(
            name,
            changed if name == "table_retry" else first_ok,
            note,
            max(0, first_try["row"] - 3) if first_try else 0,
            arrived,
        )
        if first_try and name == "table_retry":
            case("table_direct", first_ok, note, max(0, first_try["row"] - 3), arrived)
    audit_data = dict(
        cases=cases,
        gains=[
            dict(row=i, tick=int(t[i]["ticks"]), before=int(t[i - 1]["log"]), after=int(t[i]["log"]))
            for i in gains
        ],
        breaks=breaks,
        attempts=[
            dict(**a, **(face_cells(a["phases"][1]) if len(a["phases"]) == 3 else {})) for a in attacks
        ],
    )
    return audit_data, windows


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = read_rows(PRIOR / "samples.jsonl")
    partitions = {r["seed"]: r["split"] for r in prior}
    prior_seeds = set(partitions)
    seen = defaultdict(set)
    samples, episodes, all_windows = [], [], []
    shoreline_screen = {
        r["seed"] for p in (HERE / "screen").glob("*.jsonl") for r in read_rows(p) if r["accepted"]
    }
    for p in sorted((HERE / "raw").glob("*.npz")):
        with np.load(p) as f:
            t = json.loads(str(f["trace"]))
            m = json.loads(str(f["metadata"]))
            seed = m["seed"]
            m.setdefault(
                "water_only",
                m["scenario"] == "shore_entry" or m["scenario"] == "water" and seed in shoreline_screen,
            )
            assert seed not in prior_seeds and seed not in (
                *EVAL_SEEDS,
                3860,
                3861,
                3862,
                3863,
                3876,
                3884,
                3885,
                3886,
            )
            split = "validation" if seed % 2 else "train"
            assert partitions.setdefault(seed, split) == split
            arrays = {k: f[k] for k in ("vec", "mask", "pov", "labels")}
            labels = arrays["labels"]
            n = len(labels)
            assert len(t) == n + 1 and arrays["pov"].shape == (n, 64, 64, 3)
            assert (
                arrays["mask"][np.arange(n), labels].all()
                and (task_of_vectors(arrays["vec"]) == TASK_INDEX["survive_day"]).all()
            )
            assert [MACROS[a] for a in labels] == [r["macro"] for r in t[1:]]
            info, windows = audit(t, m, arrays["pov"])
            excluded = set(m["setup"]) | {a["row"] for a in m["attempts"] if not a.get("new_table")}
            selected = set()
            for w in windows:
                assert 0 <= w["start"] < w["stop"] <= n
                selected.update(range(w["start"], w["stop"]))
                all_windows.append(dict(source=rel(p), seed=seed, split=split, **w))
            # The audit range includes the trigger. Only the teacher's response is supervision.
            selected -= excluded
            fingerprints = {
                i: hashlib.sha256(
                    arrays["vec"][i].tobytes()
                    + arrays["pov"][i].tobytes()
                    + arrays["mask"][i].tobytes()
                    + labels[i].tobytes()
                ).digest()
                for i in selected
            }
            selected = {i for i in selected if fingerprints[i] not in seen[seed]}
            seen[seed].update(fingerprints.values())
            for a, b in runs(selected):
                dest = OUT / f"{p.stem}_{a}_{b}.npz"
                np.savez_compressed(dest, **{k: v[a:b] for k, v in arrays.items()})
                samples.append(
                    dict(
                        path=rel(dest),
                        source=rel(p),
                        source_sha256=sha(p),
                        sha256=sha(dest),
                        start=a,
                        stop=b,
                        seed=seed,
                        split=split,
                        task="survive_day",
                        selection="dagger01_feedback",
                        decisions=b - a,
                        from_tick=int(t[a]["ticks"]),
                        to_tick=int(t[b]["ticks"]),
                        actions=dict(Counter(MACROS[l] for l in labels[a:b])),
                    )
                )
            episodes.append(
                dict(
                    source=rel(p),
                    sha256=sha(p),
                    seed=seed,
                    split=split,
                    scenario=m["scenario"],
                    water_only=m["water_only"],
                    setup=m["setup"],
                    corrective_actions=m["correction"],
                    excluded=sorted(excluded),
                    decisions=n,
                    end_tick=int(t[-1]["ticks"]),
                    **info,
                )
            )
    write_jsonl(HERE / "episodes.jsonl", episodes)
    write_jsonl(HERE / "windows.jsonl", all_windows)
    write_jsonl(OUT / "added_samples.jsonl", samples)
    write_jsonl(OUT / "samples.jsonl", prior + samples)
    for split in ("train", "validation"):
        paths = (PRIOR / (split + ".txt")).read_text().splitlines() + [
            r["path"] for r in samples if r["split"] == split
        ]
        assert len(set(paths)) == len(paths)
        (OUT / (split + ".txt")).write_bytes(("\n".join(paths) + "\n").encode())
    for e in episodes:
        print(e["seed"], e["decisions"], {k: int(v["success"]) for k, v in e["cases"].items()})


if __name__ == "__main__":
    build()
