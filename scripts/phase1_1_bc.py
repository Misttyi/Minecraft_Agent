"""Phase 1.1 B. Fine-tune the fixed Conditional BC and evaluate with Manager A."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import fcntl
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import signal
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_agent import Dispatch, SkillAgent
from mc_rl.skill_bc import PACKAGE, ConditionalBC, FrozenData, read_json, route_mask
from scripts.phase1_1_manager import episode, wall_timeout, dump_line, serial
from scripts.phase1_skill_bc import save_pt, write_json

RUN = ROOT / "runs/bc/phase1_1_bc"
MANAGER = ROOT / "runs/bc/phase1_1_manager"
DATA = ROOT / "runs/demo/phase0_v2"
OLD = ROOT / "runs/bc/phase1_skill_bc_v2"
WEIGHTS = OLD / "conditional/bc.pt"
SOURCE_SHA = "6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883"
MANAGER_COMMIT = "02b471d91696e6d1cfb61db284ebd4ed187ac511"
A_HASHES = {"interface.json": "d539a87948b118183aae14001322794abf880adb693dae30ba47674ef9728e47",
            "routes.json": "fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee",
            "lock.json": "68f199418dbb5e4cdc5c3f0a1f195f48e166654905862c9a9a1d5d34e50d5bc9"}
QUOTAS = dict(navigation=1800, gathering=1380, crafting=720, recovery=840, shelter=600,
              food=360, survival=180, hunting=60, combat=60)
CONFIG = dict(seed=3303, epochs=6, max_updates=282, batch=128, lr=5e-5, optimizer="Adam",
              loss="masked_cross_entropy", class_weight=1, device="cpu", init=SOURCE_SHA,
              manager=MANAGER_COMMIT, train_game_decisions=0, train_game_episodes=0)
MOVING = {"forward", "forward_jump"}
BIG_TURN = {"turn_left_big", "turn_right_big"}
COARSE = {
    "goal:gathering": dict(approach=400, pickup=350, harvest=250),
    "goal:navigation": dict(moving=500, big_turn=300, other=200),
}
PROTOCOL = dict(pov_size=64, detector=None, greedy=True, action_repeat=1,
                training=dict(decisions=0, episodes=0),
                minerl=dict(seeds=[91031521, 91031537, 91031551], ticks_per_world=23800,
                            max_starts=3, max_ticks=71400, max_macros=8925, wall_seconds=3600, instances=1),
                mock=dict(seeds=[91031001], ticks_per_world=1100))
WEIGHTING = dict(gather=0.35, navigation=0.20, craft=0.15, recovery=0.15, shelter=0.15)
CORE = {
    "gather": ("goal:gathering/search", "goal:gathering/approach", "goal:gathering/harvest", "goal:gathering/pickup"),
    "navigation": ("goal:navigation/forward", "goal:navigation/forward_jump"),
    "craft": ("crafting/process_materials", "crafting/make_table", "crafting/place_table", "crafting/make_tools"),
    "recovery": ("recovery/leave_water", "recovery/restore_air", "recovery/unstick"),
    "shelter": ("goal:shelter", "shelter/dig", "shelter/seal"),
}
PRESERVE = {"gathering/harvest": (378, 388), "crafting/place_table": (30, 32),
            "meal": (24, 27)}


def manager_contract(manager):
    if {name: file_sha(manager / name) for name in A_HASHES} != A_HASHES:
        raise ValueError("A input differs from its accepted freeze")
    for name, fingerprint in read_json(manager / "lock.json")["files"].items():
        path = (ROOT if "/" in name else manager) / name
        if file_sha(path) != fingerprint:
            raise ValueError("A runtime input changed: " + name)
    interface = read_json(manager / "interface.json")
    if (interface["contract_version"] != "phase1.1.v1" or interface["macro_table"] != list(MACROS)
            or interface["data_sha256"] != PACKAGE or interface["checkpoint_sha256"] != SOURCE_SHA
            or file_sha(WEIGHTS) != SOURCE_SHA
            or file_sha(OLD / "condition_map.json") != interface["condition_map_sha256"]):
        raise ValueError("A/Phase 1 contract differs")
    return interface, read_json(manager / "routes.json")


def assert_seed_isolation(data, manager):
    from survive_day.constants import EVAL_SEEDS
    reserved = set(EVAL_SEEDS) | data.reserved_seeds
    for path in (OLD / "protocol.json", manager / "protocol.json"):
        for spec in read_json(path).values():
            if isinstance(spec, dict):
                reserved.update(spec.get("seeds", []))
    seeds = PROTOCOL["minerl"]["seeds"]
    if len(set(seeds)) != 3 or reserved.intersection(seeds):
        raise ValueError("evaluation seeds overlap a frozen experiment")


def validation_rows(data, vocab):
    for i, row in enumerate(data.rows["validation"]):
        for condition in data.eligible["validation"][i]:
            stage = row.fine.split("/")[1]
            groups = [condition]
            if condition == "goal:gathering":
                groups.append(condition + "/" + stage)
            if condition == "goal:navigation":
                groups.append(condition + "/" + MACROS[row.action])
            if condition == row.fine and condition in ("food/equip", "food/consume"):
                groups.append("meal")
            yield i, vocab[condition]["id"], groups


def prepare(run, source, manager):
    interface, routes = manager_contract(manager)
    data = FrozenData(source)
    assert_seed_isolation(data, manager)
    for side, rows in data.rows.items():
        data.rows[side] = [replace(row, coarse="") if row.coarse == "goal:shelter"
                           and row.fine != "shelter/site" else row for row in rows]
    vocab = data.conditions(routes)
    ids = {k: v["id"] for k, v in vocab.items()}
    if ids != {k: v["id"] for k, v in interface["conditions"].items()}:
        raise ValueError("condition IDs differ from the A interface")
    sample_rules = dict(skill_targets=QUOTAS, skill_order=list(QUOTAS), coarse_targets=COARSE,
        hierarchy=["skill", "condition_slice", "original_phase", "world", "window", "physical_row"],
        phase_weight="sqrt(frozen_train_rows)", repeat_max=4, rare_stage_max_rows=5,
        rare_stage_repeat_max=2, verify_cap=150, overflow=["navigation", "gathering", "recovery"],
        shelter_coarse_source=["shelter/site"], shelter_dig_seal="fine diagnostic; rules in A",
        hunting_coarse_every_other_draw=True)
    points = list(validation_rows(data, vocab))
    expected = defaultdict(list)
    worlds = defaultdict(set)
    for i, _, groups in points:
        for key in groups:
            expected[key].append(i)
            worlds[key].add(data.rows["validation"][i].world)
    criteria = {group: {part: {"rows": len(expected[part]), "worlds": sorted(worlds[part]),
                               "scored": len(expected[part]) >= 10 and len(worlds[part]) >= 2}
                        for part in parts} for group, parts in CORE.items()}
    write_json(run / "config.json", {**CONFIG, "core_weights": WEIGHTING, "core": criteria,
              "preserve": PRESERVE, "early_stop": "two epochs without improving a qualified candidate, >=3"},
              freeze=True)
    write_json(run / "condition_map.json", {"conditions": vocab, "runtime": interface["runtime"],
               "source": "FrozenData path,row; original task one-hot and original phases",
               "shelter_active": ["shelter/site"]}, freeze=True)
    dispatch = {}
    for name, row in vocab.items():
        train, val = (sum(row[side].values()) for side in ("train", "validation"))
        status = interface["conditions"][name]["status"]
        if train == 0:
            status = "rules"
        elif status == "eligible" and val < routes["trial"]["min_validation"]:
            status = "limited"
        dispatch[name] = dict(id=row["id"], status=status, train_rows=train,
                              validation_rows=val, worlds=row["worlds"])
    write_json(run / "dispatch.json", dict(schema_version="phase1.v2", conditions=dispatch,
               condition_map_sha256=file_sha(run / "condition_map.json")), freeze=True)
    Dispatch.load(run / "dispatch.json", condition_map=run / "condition_map.json")
    write_json(run / "sampling.json", sample_rules, freeze=True)
    write_json(run / "protocol.json", PROTOCOL, freeze=True)
    return data, routes, vocab, points, criteria


def draw_epoch(data, vocab, epoch):
    """Draw once from a shared physical population with deterministic per-slice budgets."""
    rows, allowed = data.rows["train"], data.eligible["train"]
    stage_counts = Counter(row.fine for row in rows)
    caps = np.array([2 if stage_counts[r.fine] <= 5 else 4 for r in rows])
    initial_caps = caps.copy()
    sqrt = {key: value ** 0.5 for key, value in stage_counts.items()}
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG["seed"], epoch]))
    credited, by_slice, shortages, reassigned = Counter(), Counter(), {}, Counter()
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    table = []
    for i, row in enumerate(rows):
        for name in allowed[i]:
            if name == row.fine:
                if row.fine == "shelter/site":
                    continue
                bucket = "verify" if name == "shelter/verify" else "fine:" + row.skill
            elif name == "goal:gathering":
                stage = row.fine.split("/")[1]
                bucket = name + ":" + ("approach" if row.skill == "navigation" else stage)
            elif name == "goal:navigation":
                a = MACROS[row.action]
                bucket = name + ":" + ("moving" if a in MOVING else "big_turn" if a in BIG_TURN else "other")
            else:
                bucket = name
            pools[bucket][row.fine][row.world][row.path].append((i, name))

    def choose(keys, weights=None):
        keys = sorted(keys)
        if weights is None:
            return keys[rng.integers(len(keys))]
        p = np.array([weights[k] for k in keys])
        return keys[rng.choice(len(keys), p=p / p.sum())]

    def draw(bucket):
        phases = pools[bucket]
        while phases:
            phase = choose(phases, sqrt)
            worlds = phases[phase]
            world = choose(worlds)
            windows = worlds[world]
            path = choose(windows)
            candidates = windows[path]
            pos = rng.integers(len(candidates))
            i, condition = candidates[pos]
            selected = caps[i] > 0
            if selected:
                caps[i] -= 1
                credited[rows[i].skill] += 1
                by_slice[bucket] += 1
                table.append((i, vocab[condition]["id"]))
            if caps[i] == 0:
                candidates[pos] = candidates[-1]
                candidates.pop()
                if not candidates:
                    del windows[path]
                if not windows:
                    del worlds[world]
                if not worlds:
                    del phases[phase]
            if selected:
                return True
        return False

    def allocated(bucket, count):
        return sum(1 for _ in range(count) if draw(bucket))

    for name, targets in COARSE.items():
        for category, count in targets.items():
            bucket = name + ":" + category
            got = allocated(bucket, count)
            if got < count:
                shortages[bucket] = count - got
    allocated("goal:shelter", 140)
    allocated("verify", 150)
    for skill, quota in QUOTAS.items():
        left = quota - credited[skill]
        for ordinal in range(left):
            bucket = "fine:" + skill
            if skill == "hunting" and ordinal % 2 == 0 and draw("goal:hunting"):
                continue
            if not draw(bucket):
                break
    deficits = {skill: max(0, quota - credited[skill]) for skill, quota in QUOTAS.items()}
    for source in QUOTAS:
        deficit = deficits[source]
        for _ in range(deficit):
            choices = {key: QUOTAS[key] for key in ("navigation", "gathering", "recovery")}
            while choices:
                dest = choose(choices, choices)
                if draw("fine:" + dest):
                    reassigned[source, dest] += 1
                    break
                del choices[dest]
            if not choices:
                reassigned[source, "shortfall"] += 1
    rng.shuffle(table)
    sequence = np.array(table, dtype=np.int64).reshape(-1, 2)
    names = {v["id"]: k for k, v in vocab.items()}
    uses = Counter(int(i) for i, _ in sequence)
    if any(n > initial_caps[i] for i, n in uses.items()) or by_slice["verify"] > 150:
        raise ValueError("sampling cap exceeded")
    if any(names[int(cid)] not in allowed[int(i)] for i, cid in sequence):
        raise ValueError("sampled an unavailable condition")
    info = {key: Counter(getattr(rows[i], key) for i, _ in sequence)
            for key in ("fine", "world", "origin")}
    info.update(epoch=epoch, rows=len(sequence), unique=len(uses), skill_targets=QUOTAS,
        skill_actual=credited, slices=by_slice, shortages=shortages,
        redistribution=[{"from": a, "to": b, "rows": n} for (a, b), n in reassigned.items()],
        action=Counter(MACROS[rows[i].action] for i, _ in sequence),
        conditions=Counter(names[cid] for _, cid in sequence),
        condition_actions={name: Counter(MACROS[rows[i].action] for i, cid in sequence
                           if names[cid] == name) for name in vocab},
        condition_unique={name: len({int(i) for i, cid in sequence if names[cid] == name})
                          for name in vocab})
    return sequence, info


def sampling(run, data, vocab, epoch):
    sequence, report = draw_epoch(data, vocab, epoch)
    folder = run / "sampling"
    folder.mkdir(exist_ok=True)
    path = folder / ("epoch_%02d.npy" % epoch)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), sequence):
            raise ValueError("sampling sequence does not replay")
    else:
        with path.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, sequence, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
    report["sequence_sha256"] = file_sha(path)
    write_json(path.with_suffix(".json"), report, freeze=True)
    return sequence, report
