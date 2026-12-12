"""Phase 1.2 joint acceptance: run CBC1.1 + M1.2 on the real MineRL runtime.

This entry reuses the Phase 1.1 B real-evaluation harness (episode logging, macro
trace, per-skill review and summary) but wires the frozen M1.2 Manager runtime
instead of B's frozen Manager. The frozen CBC1.1 weights, B dispatch/condition_map
and M1.2 routes/lock are consumed read-only.

Commands:
    python scripts/phase1_2_joint_eval.py check              # config + environment check
    python scripts/phase1_2_joint_eval.py eval --env mock    # local smoke
    python scripts/phase1_2_joint_eval.py eval --env minerl  # real game evaluation
"""

import argparse
import fcntl
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_agent import Dispatch
from mc_rl.skill_bc import ConditionalBC, read_json
from scripts.phase1_1_bc import RecordedAgent, review_episode, summary
from scripts.phase1_1_manager import episode, wall_timeout
from scripts.phase1_2_manager import (BC_RUN, CHECKPOINT, CONDITION_MAP, DISPATCH,
                                      binding as m12_binding, material)
from survive_day.survive_specs import require_java8

RUN = ROOT / "runs/bc/phase1_2_joint_eval"
M12_RUN = ROOT / "runs/bc/phase1_2_manager"
WEIGHTS = BC_RUN / "conditional/bc.pt"
CONTRACT = "phase1.2.v1"
BASE = "aa73eabfb927416712356f8be0e42630f6b9de4d"

PROTOCOL = dict(
    pov_size=64, detector=None, greedy=True, action_repeat=1,
    training=dict(decisions=0, episodes=0),
    minerl=dict(seeds=[91031537, 91031551, 91031611], ticks_per_world=23800,
                max_starts=3, max_ticks=71400, max_macros=8925,
                wall_seconds=3600, instances=1),
    mock=dict(seeds=[91031001], ticks_per_world=1100),
)


def load_joint_agent():
    """Load CBC1.1 + M1.2 Manager and return the recording runtime agent."""
    if file_sha(WEIGHTS) != CHECKPOINT:
        raise ValueError("expected the frozen CBC1.1 checkpoint")
    if read_json(M12_RUN / "lock.json") != m12_binding():
        raise ValueError("M1.2 runtime differs from its independent lock")
    dispatch, routes = material()
    torch.set_num_threads(2)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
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

    agent = RecordedAgent(policy, routes=routes, dispatch=dispatch, detector=None)
    agent.decision_limit = PROTOCOL["minerl"]["max_macros"]
    return agent


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def configuration():
    from mc_rl.features import vector_size
    dispatch, routes = material()
    return {
        "contract_version": CONTRACT,
        "base_commit": BASE,
        "bc_model": "CBC1.1",
        "manager": "M1.2",
        "weights": WEIGHTS.relative_to(ROOT).as_posix(),
        "weights_sha256": CHECKPOINT,
        "routes": (M12_RUN / "routes.json").relative_to(ROOT).as_posix(),
        "routes_sha256": file_sha(M12_RUN / "routes.json"),
        "dispatch": DISPATCH.relative_to(ROOT).as_posix(),
        "condition_map": CONDITION_MAP.relative_to(ROOT).as_posix(),
        "m12_lock_sha256": file_sha(M12_RUN / "lock.json"),
        "vector_size": vector_size(),
        "num_macros": NUM_MACROS,
        "num_conditions": len(dispatch.conditions),
        "protocol": PROTOCOL,
    }


def run_tests():
    python = sys.executable
    suites = ("runs/bc/phase1_1_manager/tests", "runs/bc/phase1_2_manager/tests",
              "runs/bc/phase0_manager_v2/tests")
    results = {}
    for suite in suites:
        proc = subprocess.run([python, "-B", "-m", "unittest", "discover",
                               "-s", suite, "-p", "test_*.py"],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=1200)
        results[suite] = {"returncode": proc.returncode,
                          "tail": "\n".join(proc.stdout.splitlines()[-6:])}
    return results


def check():
    RUN.mkdir(parents=True, exist_ok=True)
    dispatch, _ = material()
    config = configuration()
    write_json(RUN / "evaluation_config.json", config)

    # A single frozen-weight forward pass proves the 67/33/condition interface.
    agent = load_joint_agent()
    obs = {"pov": np.zeros((64, 64, 3), dtype=np.uint8),
           "vec": np.zeros(config["vector_size"], dtype=np.float32),
           "mask": np.ones(NUM_MACROS, dtype=bool)}
    shapes = {}
    for condition in ("goal:navigation", "goal:gathering", "goal:shelter", "shelter/verify"):
        output = agent.policy(obs, condition)
        shapes[condition] = list(np.asarray(output).shape)

    environment = {
        "python": sys.version.split()[0],
        "minerl": version("minerl"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "java": require_java8(),
        "weights_sha256": file_sha(WEIGHTS),
        "condition_ids_match": {name: info["id"] for name, info in dispatch.conditions.items()}
        == {name: cid for cid, name in
            torch.load(WEIGHTS, map_location="cpu", weights_only=True)["conditions"].items()},
        "policy_output_shapes": shapes,
        "tests": run_tests(),
    }
    write_json(RUN / "environment_check.json", environment)
    print("environment check written:", RUN / "environment_check.json")


def evaluate(kind):
    agent = load_joint_agent()
    output = RUN / "eval" / kind
    output.mkdir(parents=True, exist_ok=True)
    spec = PROTOCOL[kind]
    lock = file_sha(M12_RUN / "lock.json")
    if kind == "mock":
        result = episode(output, kind, spec["seeds"][0], spec["ticks_per_world"],
                         8925, agent, lock, None)
        review_episode(output, result, agent, 8925)
        if result["error"] or result["bc_macros"] < 2 or result["illegal_macros"]:
            raise ValueError("joint mock failed: " + str(result["error"]))
        write_json(output / "smoke_gate.json",
                   {"bc_macros": result["bc_macros"], "illegal_macros": result["illegal_macros"]})
        print("mock ok", result["game_ticks"], "ticks", result["macro_decisions"], "macros",
              result["bc_macros"], "bc", flush=True)
        return

    require_java8()
    if (sys.version_info[:2] != (3, 8) or version("minerl") not in ("0.4.4", "0.4.4+local.1")):
        raise ValueError("real evaluation requires Python 3.8 and the MineRL 0.4.4 course runtime")
    if file_sha(WEIGHTS) != CHECKPOINT:
        raise ValueError("CBC1.1 checkpoint changed")
    lock_path = M12_RUN / "lock.json"
    with (output / ".session").open("a") as session:
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipts = {p["seed"]: read_json(p) for p in output.glob("*.launch.json")}
        if any(r["status"] in ("launching", "running") or r["lock_sha256"] != lock
               for r in receipts.values()):
            raise ValueError("previous launch is unresolved or bound to another lock")
        keys = ("real_launches", "game_ticks", "macro_decisions", "elapsed_seconds")
        spent = {key: sum(r[key] for r in receipts.values()) for key in keys}
        start = monotonic()
        deadline = start + spec["wall_seconds"] - spent["elapsed_seconds"]
        import signal
        signal.signal(signal.SIGALRM, wall_timeout)
        for seed in spec["seeds"]:
            if seed in receipts:
                continue
            tick_cap = min(spec["ticks_per_world"], spec["max_ticks"] - spent["game_ticks"])
            macro_cap = spec["max_macros"] - spent["macro_decisions"]
            if min(tick_cap, macro_cap) <= 0 or monotonic() >= deadline \
                    or spent["real_launches"] >= spec["max_starts"]:
                break
            result = episode(output, kind, seed, tick_cap, macro_cap, agent, lock, deadline)
            review_episode(output, result, agent, macro_cap)
            spent.update({key: result[key] for key in keys})
            if file_sha(WEIGHTS) != CHECKPOINT:
                raise ValueError("checkpoint changed during evaluation")
            summary(output, spec, monotonic() - start, BC_RUN)
        summary(output, spec, monotonic() - start, BC_RUN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "eval"))
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        evaluate(args.env)


if __name__ == "__main__":
    main()
