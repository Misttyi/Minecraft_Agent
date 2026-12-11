"""Paired real-game evaluation: CBC1.1 + M1.2 versus DAgger candidate + M1.2."""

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
from mc_rl.phase2_dagger.constants import EVAL_BUDGET, PRIMARY_CONDITION


def load_arm(weights_path):
    from scripts.phase1_2_manager import material

    dispatch, routes = material()
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    ids = {name: cid for cid, name in checkpoint["conditions"].items()}
    if ids != {name: info["id"] for name, info in dispatch.conditions.items()}:
        raise ValueError("checkpoint and dispatch condition IDs differ")
    model = ConditionalBC(len(ids))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    @torch.inference_mode()
    def policy(obs, condition):
        batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    from scripts.phase1_1_bc import RecordedAgent

    agent = RecordedAgent(policy, routes=routes, dispatch=dispatch, detector=None)
    agent.decision_limit = EVAL_BUDGET["max_macros_per_world"]
    return agent


def load_baseline():
    from scripts.phase1_2_joint_eval import load_joint_agent

    return load_joint_agent()


def _read_macros(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    return rows


def opportunity(macros):
    for row in macros:
        if row.get("actual_condition") == PRIMARY_CONDITION \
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


def run_paired(run_dir, round_dir):
    from survive_day.survive_specs import require_java8

    require_java8()
    roster = read_json(run_dir / "locks/seed_roster.json")
    seeds = roster["evaluation"]
    output = round_dir / "eval/minerl"
    output.mkdir(parents=True, exist_ok=True)
    baseline_weights = Path("runs/bc/phase1_1_bc/conditional/bc.pt")
    candidate_weights = round_dir / "conditional/bc.pt"
    lock = file_sha(Path("runs/bc/phase1_2_manager/lock.json"))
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
        if spent_starts >= spec["max_starts"] or monotonic() >= deadline:
            break
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        arm_results = {}
        for arm in order:
            arm_output = output / arm / ("seed_%s" % seed)
            receipt = arm_output / ("seed_%s.launch.json" % seed)
            if receipt.exists():
                arm_results[arm] = read_json(arm_output / ("seed_%s.json" % seed))
                continue
            tick_cap = min(spec["ticks_per_world"], spec["max_ticks"] - spent_ticks)
            macro_cap = min(spec["max_macros_per_world"], spec["max_macros"] - spent_macros)
            if tick_cap <= 0 or macro_cap <= 0:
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
            error=result.get("error"),
        )
    b = pair["arms"]["baseline"]
    c = pair["arms"]["candidate"]
    outcome = "infra_truncated"
    if b["opportunity_tick"] is None and c["opportunity_tick"] is None:
        outcome = "no_opportunity"
    elif b["error"] or c["error"]:
        outcome = "infra_truncated"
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
    complete = [p for p in pairs
                if p["arms"]["baseline"]["opportunity_tick"] is not None
                or p["arms"]["candidate"]["opportunity_tick"] is not None]
    wins = Counter(p["outcome"] for p in pairs)
    candidate_wins = wins["candidate"]
    baseline_wins = wins["baseline"]
    promote = (len(complete) >= EVAL_BUDGET["min_complete_pairs"]
               and candidate_wins >= 2 and candidate_wins > baseline_wins)
    decision = "promote" if promote else "keep_cbc1_1"
    return dict(decision=decision, pairs=len(pairs), complete_pairs=len(complete),
                outcomes=dict(wins),
                candidate_wins=candidate_wins, baseline_wins=baseline_wins,
                promote=promote)
