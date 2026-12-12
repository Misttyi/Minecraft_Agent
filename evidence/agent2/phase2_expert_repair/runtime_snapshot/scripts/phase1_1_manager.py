"""Freeze, replay and evaluate the Phase 1.1 Manager with epoch 04."""

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import gzip
import json
from pathlib import Path
import signal
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import canonical, digest, file_sha
from mc_rl.skill_agent import Dispatch, SkillAgent
from mc_rl.skill_bc import PACKAGE, ConditionalBC, read_json
from mc_rl.survival_manager import CONFIG_PATH, decide
from scripts.phase1_skill_bc import DEFAULT_RUN as UPSTREAM_RUN, summarize_episode, write_json

RUN = ROOT / "runs/bc/phase1_1_manager"
DATA = ROOT / "runs/demo/phase0_v2"
WEIGHTS = UPSTREAM_RUN / "conditional/bc.pt"
BASE = "cf2eb4538774914665974c0b0b424fdbc4200cf5"
CHECKPOINT = "6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883"
VOCAB = UPSTREAM_RUN / "condition_map.json"
CONTRACT = "phase1.1.v1"
REQUIRED_TRACE = ("seed", "episode_id", "macro_step", "tick_before", "tick_after", "requested",
                  "actual_condition", "action", "action_source", "course_mask", "effective_mask",
                  "fallback_reason", "progress", "success", "failure", "pov", "pov_after")
EXPECTED_PROTOCOL = dict(pov_size=64, action_repeat=1, detector=None, deterministic=True,
    training=dict(decisions=0, episodes=0), minerl=dict(seeds=[91031347, 91031409],
    ticks_per_world=13000, max_starts=2, max_ticks=26000, max_macros=3250,
    wall_seconds=1800, instances=1), mock=dict(seeds=[91031001], ticks_per_world=1100))


def material(run, weights):
    if file_sha(weights) != CHECKPOINT:
        raise ValueError("expected the frozen Phase 1 epoch 04 checkpoint")
    manifest = read_json(DATA / "package_manifest.json")
    if manifest["package_sha256"] != PACKAGE or digest(canonical(manifest["files"])) != PACKAGE:
        raise ValueError("frozen data manifest mismatch")
    dispatch = Dispatch.load(run / "dispatch_epoch04.json", condition_map=VOCAB)
    upstream_lock = read_json(UPSTREAM_RUN / "lock.json")
    if file_sha(VOCAB) != upstream_lock["binding"]["condition_map.json"]:
        raise ValueError("upstream condition vocabulary changed")
    return dispatch


def interface(run, dispatch):
    return {
        "contract_version": CONTRACT, "base_commit": BASE, "task_commit": "5697b4f",
        "data_sha256": PACKAGE, "checkpoint_sha256": CHECKPOINT, "epoch": 4,
        "weights": WEIGHTS.relative_to(ROOT).as_posix(),
        "routes": "routes.json", "routes_sha256": file_sha(run / "routes.json"),
        "dispatch": "dispatch_epoch04.json", "dispatch_sha256": file_sha(run / "dispatch_epoch04.json"),
        "condition_map_sha256": file_sha(VOCAB), "macro_table": list(MACROS),
        "macro_table_sha256": digest(canonical(list(MACROS))),
        "manager_base_config_sha256": file_sha(CONFIG_PATH),
        "codec_sha256": {name: file_sha(ROOT / name) for name in (
            "mc_rl/macros.py", "mc_rl/features.py", "mc_rl/skill_bc.py")},
        "conditions": {name: {key: info[key] for key in ("id", "status", "train_rows", "validation_rows")}
                       for name, info in dispatch.conditions.items()},
        "policy": "policy(obs, condition: str) -> float[33]",
        "observations": {"pov": "uint8[64,64,3]", "vec": "float32[67]", "mask": "bool[33]"},
        "runtime": {"detector": None, "greedy": True, "routes_mask": "mc_rl.skill_bc.route_mask",
                    "coarse_conditions": {"goal:navigation": ["navigation/search", "navigation/approach"],
                                          "goal:gathering": ["gathering/locate"],
                                          "goal:hunting": ["hunting/find"],
                                          "goal:shelter": ["shelter/site"]},
                    "verify": "shelter/verify", "night": "survival/hold_night",
                    "limits": "limited conditions retain the condition and episode trial caps; rules conditions skip BC",
                    "veto": "terminal, air, acute damage and dusk preempt downstream routes; hunt and combat gates are independent",
                    "fallback": "bounded repositioning and shaft construction use rules; legal recipe target after two misses"},
        "trace_fields": list(REQUIRED_TRACE),
        "trace_semantics": {"alignment": "[tick_before, tick_after), POV indices address the local NPZ",
                            "outcomes": ["not_triggered", "preempted", "bc_wrong_action", "action_no_effect",
                                         "rule_success", "bc_success", "mixed_success", "unknown"],
                            "seal": "native place and same-item consumption with covered shaft; verify using POV",
                            "food": "same meat decreased and food increased"},
    }


def binding(run, weights):
    return {"contract_version": CONTRACT, "base_commit": BASE, "data_sha256": PACKAGE,
            "checkpoint_sha256": file_sha(weights),
            "files": {**{name: file_sha(run / name) for name in (
                "routes.json", "dispatch_epoch04.json", "interface.json", "protocol.json")},
                **{name: file_sha(ROOT / name) for name in (
                    "mc_rl/survival_manager.py", "mc_rl/skill_agent.py", "scripts/phase1_1_manager.py",
                    "mc_rl/macros.py", "mc_rl/features.py", "mc_rl/skill_bc.py",
                    "scripts/phase1_skill_bc.py", "survive_day/wrappers.py", "survive_day/survive_specs.py")}}}


def freeze(run, weights):
    dispatch = material(run, weights)
    write_json(run / "interface.json", interface(run, dispatch), freeze=True)
    write_json(run / "lock.json", binding(run, weights), freeze=True)


def load_agent(run, weights=WEIGHTS):
    dispatch = material(run, weights)
    if read_json(run / "lock.json") != binding(run, weights):
        raise ValueError("current code, configs or weight differ from the independent evaluation lock")
    torch.set_num_threads(2)
    cp = torch.load(weights, map_location="cpu", weights_only=True)
    ids = {name: cid for cid, name in cp["conditions"].items()}
    if ids != {name: info["id"] for name, info in dispatch.conditions.items()}:
        raise ValueError("checkpoint and dispatch condition IDs differ")
    model = ConditionalBC(len(ids))
    model.load_state_dict(cp["model"])
    model.eval()

    @torch.inference_mode()
    def policy(obs, condition):
        batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    return SkillAgent(policy, dispatch=dispatch, routes=read_json(run / "routes.json"), detector=None)


def replay(run):
    """Apply the new router to independent old pre-states without inventing aftermath."""
    routes = read_json(run / "routes.json")
    windows, worlds = [], []
    episodes = [path for split in ("development", "holdout")
                for path in sorted((UPSTREAM_RUN / "eval" / split).glob("*.macros.jsonl.gz"))]
    for path in episodes:
        seed = int(path.name.split(".")[0].split("_")[1])
        stats = Counter()
        first = True
        with gzip.open(path, "rt", encoding="utf-8") as trace:
            for index, line in enumerate(trace):
                old = json.loads(line)
                tick, state = old["tick"], old["state"]
                stats["boundaries"] += 1
                stats["missing_food"] += state["food"] is None
                stats["food_20"] += state["food"] == 20
                stats["no_meat"] += state["meat"] == 0
                stats["site_sneak"] += (old.get("action") == "sneak"
                                         and old["requested"]["phase_id"] == "site" and old.get("source") == "bc")
                mask = old.get("course_mask")
                if tick >= 10800 or mask is None or not mask[MACRO_INDEX["craft_planks"]]:
                    continue
                stats["legal_planks"] += 1
                old_skill = old["requested"]["skill_id"]
                stats["old_gather_or_navigation"] += old_skill in ("gathering", "navigation")
                stats["old_crafting"] += old_skill == "crafting"
                decision, _ = decide(dict(tick=tick, clock="measured", episode=seed, state=state,
                                          obs={"mask": mask}, task="survive_day", phase1_routes=routes,
                                          goal_hunting_supported=True), None)
                stats["new_process_materials"] += decision.reason == "recipe_craft_planks"
                if first:
                    windows.append(dict(seed=seed, tick=tick, macro_index=index,
                                        upstream_trace=path.relative_to(ROOT).as_posix(),
                                        pov_file=path.name.replace(".macros.jsonl.gz", ".pov.npz"),
                                        pov_index=index, state=state, course_mask=mask,
                                        old_requested=old["requested"], old_action=old.get("action"),
                                        new_requested=asdict(decision)))
                    first = False
        worlds.append(dict(seed=seed, **stats))
    if len(worlds) != 5 or not windows or any(row["new_requested"]["reason"] != "recipe_craft_planks"
                                             for row in windows):
        raise ValueError("first legal craft_planks replay failed")
    write_json(run / "replay.json", dict(worlds=worlds, windows=windows, status="dispatch_only"))
    print(json.dumps(worlds), flush=True)


def serial(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def dump_line(stream, row):
    stream.write(json.dumps(row, default=serial, allow_nan=False, separators=(",", ":")) + "\n")


def trace_row(seed, index, a, b, base, mixed_recipes):
    result, action = b["previous_result"], a["action"]
    if not a["course_mask"][MACRO_INDEX[action]] or not a["effective_mask"][MACRO_INDEX[action]]:
        raise ValueError("selected macro is masked: " + action)
    if any(value and not course for value, course in zip(a["effective_mask"], a["course_mask"])):
        raise ValueError("effective mask expands course legality")
    target = a.get("recipe_opportunity")
    status = "not_triggered" if not target else "unknown"
    if a.get("interrupted") == "danger_preempted":
        status = "preempted"
    elif target and action != target and a["source"] == "bc":
        status = "bc_wrong_action"
        mixed_recipes.add(target)
    elif result.get("failure_reason") == "expected_action_no_effect":
        status = "action_no_effect"
        if a["source"] == "bc":
            mixed_recipes.add(target)
    elif result.get("success") is True or (target and action == target and result.get("progress") is True):
        status = "bc_success" if a["source"] == "bc" else "mixed_success" if target in mixed_recipes else "rule_success"
        mixed_recipes.discard(target)
    return {**a, "seed": seed, "episode_id": str(seed), "macro_step": index,
            "tick_before": a["tick"], "tick_after": b["tick"], "action_source": a["source"],
            "actual_condition": a.get("actual_condition"), "fallback_reason": a.get("fallback_reason"),
            "progress": result.get("progress"), "success": result.get("success"),
            "failure": result.get("failure_reason") or a.get("interrupted") or result.get("failure"),
            "status": status, "state_after": b["state"], "evidence_after": b["evidence"],
            "food_observation_after": b["food_observation"],
            "pov": {"file": base.name + ".pov.npz", "index": index},
            "pov_after": {"file": base.name + ".pov.npz", "index": index + 1}}


def food_value(value):
    return None if value is None else float(value)


def episode(output, kind, seed, tick_cap, macro_cap, agent, lock, deadline):
    from mc_rl.mock_env import MockSurviveEnv
    from survive_day import make_env
    from survive_day.eval import AgentEnvView

    base = output / ("seed_%s" % seed)
    receipt = base.with_suffix(".launch.json")
    if receipt.exists() and kind == "minerl":
        raise ValueError("seed launch already charged")
    cost = dict(seed=seed, env=kind, lock_sha256=lock, status="launching",
                real_launches=int(kind == "minerl"), wrapper_calls=0, game_ticks=0,
                macro_decisions=0, elapsed_seconds=0)
    write_json(receipt, cost)
    start = monotonic()
    env = raw = view = None
    tick = 0
    frames, ticks = [], []
    info = {}
    observed_food = Counter()
    stop, error = "tick_cap", None
    if deadline is not None:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - start))
    try:
        env = (make_env(seed, action_repeat=1, strip_reward=True, resolution=(64, 64)) if kind == "minerl"
               else MockSurviveEnv(seed=seed, action_repeat=1, privileged=False))
        view = AgentEnvView(env)
        raw = env.reset()
        if raw["pov"].shape != (64, 64, 3):
            raise ValueError("unexpected course POV resolution")
        done = False
        with gzip.open(base.with_suffix(".steps.jsonl.gz"), "wt", encoding="utf-8") as step_log:
            while tick < tick_cap and not done:
                before = len(agent.macros) if agent._env is view else 0
                if before >= macro_cap and not agent.queue:
                    stop = "macro_cap"
                    break
                action = agent(raw, view, tick=tick)
                after = len(agent.macros)
                if after > before:
                    frames.append(raw["pov"].copy())
                    ticks.append(tick)
                    cost["macro_decisions"] = after
                if action is None:
                    stop = "terminal"
                    break
                raw, _, done, info = env.step(action)
                tick_after = int(info["survival_steps"])
                cost.update(wrapper_calls=cost["wrapper_calls"] + 1, game_ticks=tick_after)
                if tick_after != tick + 1:
                    raise ValueError("repeat=1 must advance exactly one wrapper game tick")
                raw_food = food_value((raw.get("life_stats") or {}).get("food"))
                wrapped_food = food_value(info.get("food"))
                observed_food[str(raw_food)] += 1
                if raw_food != wrapped_food:
                    observed_food["wrapper_mismatch"] += 1
                dump_line(step_log, dict(tick=tick, macro=after - 1, native=action,
                                         raw_food=raw_food, wrapper_food=wrapped_food))
                tick = tick_after
                if tick % 500 == 0:
                    write_json(receipt, dict(cost, status="running", elapsed_seconds=monotonic() - start))
            if done:
                stop = "environment_done"
    except Exception as exc:
        error = repr(exc)
        stop = "wall_cap" if isinstance(exc, TimeoutError) else "failed"
    finally:
        cost.update(status=stop, elapsed_seconds=monotonic() - start, error=error)
        write_json(receipt, cost)
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                cost["cleanup_error"] = repr(exc)
        if deadline is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)

    rows, skills, events = [], {}, []
    if raw is not None and agent._env is view and agent.boundaries and tick > agent.boundaries[-1]["tick"]:
        agent(raw, view, tick=tick, terminal=True)
        frames.append(raw["pov"].copy())
        ticks.append(tick)
    if agent._env is view and agent.boundaries:
        boundaries = agent.boundaries
        if len(frames) < len(boundaries):
            frames.append(raw["pov"].copy())
            ticks.append(boundaries[-1]["tick"])
        if len(ticks) != len(boundaries) or any(t != b["tick"] for t, b in zip(ticks, boundaries)):
            raise ValueError("boundary POV alignment differs")
        mixed = set()
        rows = [trace_row(seed, i, a, b, base, mixed) for i, (a, b) in
                enumerate(zip(boundaries, boundaries[1:])) if a.get("action") and a["emitted_steps"]]
        with gzip.open(base.with_suffix(".macros.jsonl.gz"), "wt", encoding="utf-8") as trace:
            for row in rows:
                dump_line(trace, row)
        np.savez_compressed(base.with_suffix(".pov.npz"), ticks=np.asarray(ticks), pov=np.asarray(frames))
        closed = boundaries[:len(rows) + 1]
        skills, events, _ = summarize_episode(closed)
    result = dict(cost, stop=stop, food_observations=observed_food, skills=skills, events=events,
                  outcomes=Counter(row["status"] for row in rows), windows=evidence_windows(rows),
                  life=food_value(info.get("life")), elapsed_seconds=monotonic() - start,
                  first_wood_tick=next((entry["tick"] for entry in events if entry["event"] == "wood"), None),
                  bc_macros=sum(row["action_source"] == "bc" for row in rows),
                  illegal_macros=0, complete_after_states=len(rows))
    write_json(base.with_suffix(".json"), result)
    write_json(receipt, {key: result[key] for key in cost})
    print(seed, stop, "ticks", tick, "macros", cost["macro_decisions"], "BC", result["bc_macros"], flush=True)
    return result


def evidence_windows(rows):
    recipes, opportunities = {}, Counter()
    for row in rows:
        legal = row["course_mask"][MACRO_INDEX["craft_planks"]]
        if legal:
            recipes.setdefault("first_planks_legal_tick", row["tick_before"])
        options = row["recipe_opportunity"]
        if options:
            item = recipes.setdefault(options, dict(dispatch_tick=row["tick_before"], actions=[]))
            if row["action"] == options and len(item["actions"]) < 8:
                item["actions"].append({key: row[key] for key in (
                    "macro_step", "tick_before", "tick_after", "action_source", "status",
                    "state", "state_after", "evidence_after", "pov", "pov_after")})
        skill = row["requested"].skill_id
        opportunities["daytime_legal_planks"] += legal and row["tick_before"] < 10800
        opportunities["legal_planks_preempted_by_dusk"] += legal and skill in ("shelter", "survival")
        food, meat = row["state"]["food"], row["state"]["meat"]
        opportunities["food_eligible_state"] += food is not None and food <= 15
        opportunities["meal_eligible_state"] += food is not None and food <= 15 and (meat or 0) > 0
        opportunities["no_meat"] += meat == 0
        opportunities[skill + "/" + row["requested"].phase_id] += 1
    return dict(recipes=recipes, opportunities=opportunities)


def evaluate(run, weights, kind):
    agent = load_agent(run, weights)
    protocol = read_json(run / "protocol.json")
    output = run / "eval" / kind
    output.mkdir(parents=True, exist_ok=True)
    lock = file_sha(run / "lock.json")
    spec = protocol[kind]
    if kind == "mock":
        result = episode(output, kind, spec["seeds"][0], spec["ticks_per_world"], 3250, agent, lock, None)
        if result["error"] or result["bc_macros"] < 2:
            raise ValueError("fixed-weight mock failed: " + str(result["error"]))
        return
    import fcntl
    from importlib.metadata import version
    from survive_day.survive_specs import require_java8

    runtime = dict(python=sys.version.split()[0], minerl=version("minerl"))
    if sys.version_info[:2] != (3, 8) or runtime["minerl"] not in ("0.4.4", "0.4.4+local.1"):
        raise ValueError("real evaluation requires Python 3.8 and the MineRL 0.4.4 course runtime")
    print("real runtime:", runtime, flush=True)
    if protocol != EXPECTED_PROTOCOL:
        raise ValueError("real protocol differs from the authorized budget")
    require_java8()
    with (output / ".session").open("a") as session:
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipts = [read_json(path) for path in output.glob("*.launch.json")]
        if any(r["status"] in ("launching", "running") or r["lock_sha256"] != lock for r in receipts):
            raise ValueError("an interrupted launch has unclosed spend or another lock; reconcile its ledger")
        spent = Counter()
        cost_keys = ("real_launches", "game_ticks", "macro_decisions", "elapsed_seconds")
        for receipt in receipts:
            for key in cost_keys:
                spent[key] += receipt[key]
        start = monotonic()
        deadline = start + spec["wall_seconds"] - spent["elapsed_seconds"]
        signal.signal(signal.SIGALRM, wall_timeout)
        for seed in spec["seeds"]:
            if any(row["seed"] == seed for row in receipts):
                continue
            tick_cap = min(spec["ticks_per_world"], spec["max_ticks"] - spent["game_ticks"])
            macro_cap = spec["max_macros"] - spent["macro_decisions"]
            if tick_cap <= 0 or macro_cap <= 0 or monotonic() >= deadline or spent["real_launches"] >= spec["max_starts"]:
                break
            result = episode(output, kind, seed, tick_cap, macro_cap, agent, lock, deadline)
            for key in cost_keys:
                spent[key] += result[key]
            if file_sha(weights) != CHECKPOINT:
                raise ValueError("checkpoint changed during evaluation")
        write_json(output / "budget.json", dict(lock_sha256=lock, spent=spent,
                                                session_wall_seconds=monotonic() - start,
                                                training=protocol["training"], runtime=runtime, max=spec))


def wall_timeout(signum, frame):
    raise TimeoutError("shared real evaluation wall deadline reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "replay", "eval"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.run, args.weights)
    elif args.command == "replay":
        if read_json(args.run / "lock.json") != binding(args.run, args.weights):
            raise ValueError("replay inputs differ from frozen candidate")
        replay(args.run)
    else:
        evaluate(args.run, args.weights, args.env)


if __name__ == "__main__":
    main()
