"""Paired real-game evaluation: CBC1.1 + M1.3 versus DAgger candidate + M1.3."""

from __future__ import annotations

import gzip
import json
import signal
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_agent import Dispatch
from mc_rl.skill_bc import ConditionalBC, read_json
from mc_rl.phase2_dagger.aggregate import write_json
from mc_rl.phase2_dagger.constants import EVAL_BUDGET, M13_HASHES, PRIMARY_CONDITIONS, ROOT, WEIGHTS


def load_arm(weights_path):
    from scripts.phase1_2_manager import material

    if any(file_sha(ROOT / p) != digest for p, digest in M13_HASHES.items()):
        raise ValueError("current Manager does not match the pinned M1.3")
    dispatch, routes = material()
    torch.set_num_threads(2)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    ids = {name: cid for cid, name in checkpoint["conditions"].items()}
    if ids != {name: info["id"] for name, info in dispatch.conditions.items()}:
        raise ValueError("checkpoint and dispatch condition IDs differ")
    model = ConditionalBC(len(ids))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    @torch.inference_mode()
    def policy(obs, condition):
        agent.model_input = dict(condition=condition, vec=obs["vec"].copy(),
                                 effective_mask=obs["mask"].copy())
        batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    from scripts.phase1_1_bc import RecordedAgent

    agent = RecordedAgent(policy, routes=routes, dispatch=dispatch, detector=None)
    agent.decision_limit = EVAL_BUDGET["max_macros_per_world"]
    return agent


def load_baseline():
    return load_arm(WEIGHTS)


def _read_macros(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    return rows


def opportunity(macros):
    for row in macros:
        if row.get("actual_condition") in PRIMARY_CONDITIONS \
                and row.get("action_source") == "bc" and row.get("action"):
            return row["tick_before"]
    return None


def first_wood(macros):
    for row in macros:
        before = row.get("state") or {}
        after = row.get("state_after") or {}
        if after.get("log") is not None and before.get("log") is not None \
                and after["log"] > before["log"]:
            return row["tick_after"]
    return None


def run_arm(output, seed, agent, kind, tick_cap, macro_cap, lock, deadline):
    from scripts.phase1_1_bc import review_episode
    from scripts.phase1_1_manager import episode

    output.mkdir(parents=True, exist_ok=True)
    agent.decision_limit = macro_cap
    result = episode(output, "minerl", seed, tick_cap, macro_cap, agent, lock, deadline)
    review_episode(output, result, agent, macro_cap)
    return result


def run_baseline_regression(run_dir, round_dir):
    """Run the planned baseline arm on fresh worlds after the candidate gate closes."""
    from survive_day.survive_specs import require_java8

    require_java8()
    selection = read_json(round_dir / "conditional/offline_metrics.json")
    gate = read_json(round_dir / "data/train_gate.json")
    if selection.get("selection") in ("qualified", "evaluation_only"):
        raise ValueError("use the planned paired evaluation for a qualified candidate")
    if gate["passed"] and selection.get("selection") != "keep_cbc1_1":
        raise ValueError("finish candidate selection before using baseline-only evaluation")

    seeds = read_json(run_dir / "locks/seed_roster.json")["evaluation"]
    output = round_dir / "eval/minerl"
    lock = file_sha(run_dir / "locks/inputs.json")
    spec = EVAL_BUDGET
    deadline = monotonic() + spec["wall_seconds"]

    def timeout(signum, frame):
        raise TimeoutError("M1.3 baseline evaluation wall deadline reached")

    signal.signal(signal.SIGALRM, timeout)
    worlds = []
    for seed in seeds[:spec["min_complete_pairs"]]:
        arm = output / "baseline" / f"seed_{seed}"
        path = arm / f"seed_{seed}.json"
        if monotonic() >= deadline:
            break
        if path.exists():
            result = read_json(path)
        else:
            print(f"MineRL CBC1.1 + M1.3 baseline evaluation seed={seed}", flush=True)
            result = run_arm(arm, seed, load_baseline(), "baseline", spec["ticks_per_world"],
                             spec["max_macros_per_world"], lock, deadline)
        trace = arm / f"seed_{seed}.macros.jsonl.gz"
        rows = _read_macros(trace) if trace.is_file() else []
        timeline = [(r["tick_before"], r["requested"]["reason"]) for r in rows
                    if r["requested"]["reason"] in ("shelter_relocate", "shelter_retry_cooldown")]
        world = {key: result.get(key) for key in (
            "seed", "stop", "life", "first_wood_tick", "complete_craft_chain", "completed_day",
            "recovery_evidence", "error", "budget_limit", "macro_decisions", "game_ticks")}
        world.update(sealed="shaft_sealed" in result.get("environmental_evidence", ()),
                     relocate_macros=sum(reason == "shelter_relocate" for _, reason in timeline),
                     first_cooldown_tick=next((tick for tick, reason in timeline
                                               if reason == "shelter_retry_cooldown"), None))
        worlds.append(world)
        print("baseline", seed, "first wood", world["first_wood_tick"], "survived", world["completed_day"],
              "shelter", world["sealed"], "relocate", world["relocate_macros"], flush=True)

    complete = all(not w["error"] and not w["budget_limit"]
                   and (w["completed_day"] or w["life"] == 0) for w in worlds)
    checks = dict(
        sufficient_worlds=complete and len(worlds) >= spec["min_complete_pairs"],
        wood=sum(w["first_wood_tick"] is not None for w in worlds) >= 2,
        craft=sum(bool(w["complete_craft_chain"]) for w in worlds) >= 2,
        shelter=any(w["sealed"] for w in worlds),
        survival=sum(bool(w["completed_day"]) for w in worlds) >= 2,
        bounded_exit=any(0 < w["relocate_macros"] <= 8 and w["first_cooldown_tick"] is not None
                         for w in worlds) and all(w["relocate_macros"] <= 8 for w in worlds),
    )
    result = dict(scope="CBC1.1 + M1.3 baseline arm only", worlds=worlds, checks=checks,
                  passed=all(checks.values()), paired=False)
    write_json(output / "m13_regression.json", result)
    return result


def run_paired(run_dir, round_dir):
    from survive_day.survive_specs import require_java8

    from scripts.phase2_dagger import require_shared_budget

    require_shared_budget(run_dir)
    require_java8()
    roster = read_json(run_dir / "locks/seed_roster.json")
    seeds = roster["evaluation"]
    output = round_dir / "eval/minerl"
    output.mkdir(parents=True, exist_ok=True)
    candidate_weights = round_dir / "conditional/bc.pt"
    metrics = read_json(round_dir / "conditional/offline_metrics.json")
    if (metrics["selection"] not in ("qualified", "evaluation_only")
            or metrics["candidate_sha256"] != file_sha(candidate_weights)):
        raise ValueError("paired evaluation requires the selected checkpoint")
    lock = file_sha(run_dir / "locks/inputs.json")
    spec = EVAL_BUDGET
    spent_ticks = spent_macros = spent_starts = 0
    # Account already-completed arms when resuming an interrupted evaluation.
    for arm in ("baseline", "candidate"):
        for launch in (output / arm).glob("seed_*/seed_*.launch.json"):
            receipt = read_json(launch)
            spent_starts += receipt.get("real_launches", 0)
            spent_ticks += receipt.get("game_ticks", 0)
            spent_macros += receipt.get("macro_decisions", 0)
    start = monotonic()
    deadline = start + spec["wall_seconds"]
    def _timeout(signum, frame):
        raise TimeoutError("paired evaluation wall deadline reached")

    signal.signal(signal.SIGALRM, _timeout)
    pairs = []
    for i, seed in enumerate(seeds):
        if monotonic() >= deadline:
            break
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        arm_results = {}
        for arm in order:
            arm_output = output / arm / ("seed_%s" % seed)
            receipt = arm_output / ("seed_%s.launch.json" % seed)
            if receipt.exists():
                previous = read_json(receipt)
                if (previous["lock_sha256"] != lock or previous["seed"] != seed
                        or previous["env"] != "minerl"):
                    raise ValueError("incompatible evaluation receipt")
                arm_results[arm] = read_json(arm_output / ("seed_%s.json" % seed))
                continue
            tick_cap = min(spec["ticks_per_world"], spec["max_ticks"] - spent_ticks)
            macro_cap = min(spec["max_macros_per_world"], spec["max_macros"] - spent_macros)
            if tick_cap <= 0 or macro_cap <= 0 or spent_starts >= spec["max_starts"]:
                break
            agent = load_baseline() if arm == "baseline" else load_arm(candidate_weights)
            result = run_arm(arm_output, seed, agent, "minerl", tick_cap, macro_cap,
                             lock, deadline)
            arm_results[arm] = result
            spent_ticks += result["game_ticks"]
            spent_macros += result["macro_decisions"]
            spent_starts += result["real_launches"]
            deadline = start + spec["wall_seconds"]
        if len(arm_results) != 2:
            continue
        pair = _compare_pair(seed, arm_results, output)
        pairs.append(pair)
        write_json(output / ("pair_%s.json" % seed), pair)
    summary = _summarize(pairs)
    write_json(output / "paired_summary.json", summary)
    return summary


def _compare_pair(seed, results, output):
    pair = dict(seed=seed, order=list(results), arms={})
    for arm, result in results.items():
        base = output / arm / ("seed_%s" % seed)
        macros_path = base / ("seed_%s.macros.jsonl.gz" % seed)
        macros = _read_macros(macros_path)
        pair["arms"][arm] = dict(
            stop=result.get("stop"), game_ticks=result.get("game_ticks"),
            life=result.get("life"), first_wood_tick=result.get("first_wood_tick"),
            first_wood_evidence=first_wood(macros),
            opportunity_tick=opportunity(macros),
            bc_macros=result.get("bc_macros"),
            illegal_macros=result.get("illegal_macros"),
            error=result.get("error"), budget_limit=result.get("budget_limit"),
            wood=first_wood(macros) is not None,
            complete_craft_chain=result.get("complete_craft_chain", False),
            sealed="shaft_sealed" in result.get("environmental_evidence", ()),
            completed_day=result.get("completed_day", False),
            recovery_events=result.get("recovery_evidence", []),
            relocate_macros=sum(row["requested"]["reason"] == "shelter_relocate" or
                                row["requested"].get("recovery_reason") == "shelter_relocate"
                                for row in macros),
            action_counts=dict(Counter(row["action"] for row in macros if
                                      row.get("actual_condition") in PRIMARY_CONDITIONS)),
        )
    b = pair["arms"]["baseline"]
    c = pair["arms"]["candidate"]
    outcome = "infra_truncated"
    if any(a["error"] or a["budget_limit"] or
           (not a["completed_day"] and a["life"] != 0) for a in (b, c)):
        outcome = "infra_truncated"
    elif b["opportunity_tick"] is None and c["opportunity_tick"] is None:
        outcome = "no_opportunity"
    else:
        b_success = _opportunity_success(b)
        c_success = _opportunity_success(c)
        if c_success and not b_success:
            outcome = "candidate"
        elif b_success and not c_success:
            outcome = "baseline"
        elif b_success and c_success:
            b_lat = b["first_wood_evidence"] - b["opportunity_tick"]
            c_lat = c["first_wood_evidence"] - c["opportunity_tick"]
            delta = b_lat - c_lat
            if delta >= 160 and delta >= 0.2 * b_lat:
                outcome = "candidate"
            elif -delta >= 160 and -delta >= 0.2 * c_lat:
                outcome = "baseline"
            else:
                outcome = "tie"
        else:
            outcome = "both_failed"
    pair["outcome"] = outcome
    return pair


def _opportunity_success(arm):
    if arm["opportunity_tick"] is None or arm["first_wood_evidence"] is None:
        return False
    return 0 <= arm["first_wood_evidence"] - arm["opportunity_tick"] <= 1200


def _summarize(pairs):
    complete = [p for p in pairs if p["outcome"] not in ("infra_truncated", "no_opportunity")]
    retained = all(
        sum(bool(p["arms"]["candidate"][key]) for p in complete)
        >= sum(bool(p["arms"]["baseline"][key]) for p in complete)
        for key in ("wood", "complete_craft_chain", "sealed", "completed_day", "recovery_events"))
    wins = Counter(p["outcome"] for p in pairs)
    candidate_wins = wins["candidate"]
    baseline_wins = wins["baseline"]
    promote = (len(complete) >= EVAL_BUDGET["min_complete_pairs"]
               and candidate_wins >= 2 and candidate_wins > baseline_wins and retained)
    decision = "promote" if promote else "keep_cbc1_1"
    return dict(decision=decision, pairs=len(pairs), complete_pairs=len(complete),
                outcomes=dict(wins),
                candidate_wins=candidate_wins, baseline_wins=baseline_wins,
                promote=promote, retained=retained)
