"""Phase 1.2 · Manager 1.2 runtime on the frozen Conditional BC 1.1 weights.

M1.2 only repairs two Manager boundaries already confirmed by real replays:
  1. a placed crafting table recalled into inventory must invalidate both table
     memories and not be immediately re-placed at the same spot;
  2. a shaft that overshoots the sealing depth must stop digging mid-macro and
     leave the overshot site instead of letting the BC keep choosing dig_down.

No BC weights are modified and no new game interaction is authorized this round:
only the mock smoke and unit tests run here.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mc_rl.macros import MACROS
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import digest, canonical, file_sha
from mc_rl.skill_agent import Dispatch, SkillAgent
from mc_rl.skill_bc import PACKAGE, ConditionalBC, read_json
from scripts.phase1_1_manager import episode, wall_timeout  # noqa: F401  (mock-only reuse)

RUN = ROOT / "runs/bc/phase1_2_manager"
BC_RUN = ROOT / "runs/bc/phase1_1_bc"
DATA = ROOT / "runs/demo/phase0_v2"
WEIGHTS = BC_RUN / "conditional/bc.pt"
DISPATCH = BC_RUN / "dispatch.json"
CONDITION_MAP = BC_RUN / "condition_map.json"
CHECKPOINT = "0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6"
BASE = "2e25f0cf0729a2affcd96977d273723b37fb4f87"
CONTRACT = "phase1.2.v1"
PROTOCOL = dict(pov_size=64, detector=None, greedy=True, action_repeat=1,
                training=dict(decisions=0, episodes=0),
                minerl=dict(seeds=[], ticks_per_world=0, max_starts=0, max_ticks=0,
                            max_macros=0, wall_seconds=0, instances=1),
                mock=dict(seeds=[91031001], ticks_per_world=1100))


def material():
    if file_sha(WEIGHTS) != CHECKPOINT:
        raise ValueError("expected the frozen Conditional BC 1.1 checkpoint")
    manifest = read_json(DATA / "package_manifest.json")
    if manifest["package_sha256"] != PACKAGE or digest(canonical(manifest["files"])) != PACKAGE:
        raise ValueError("frozen data manifest mismatch")
    dispatch = Dispatch.load(DISPATCH, condition_map=CONDITION_MAP)
    routes = read_json(RUN / "routes.json")
    return dispatch, routes


def interface(dispatch):
    return {
        "contract_version": CONTRACT,
        "base_commit": BASE,
        "task": "phase1.2 manager-fix",
        "manager": "M1.2",
        "bc_model": "CBC1.1",
        "data_sha256": PACKAGE,
        "checkpoint_sha256": CHECKPOINT,
        "weights": WEIGHTS.relative_to(ROOT).as_posix(),
        "dispatch": DISPATCH.relative_to(ROOT).as_posix(),
        "condition_map": CONDITION_MAP.relative_to(ROOT).as_posix(),
        "condition_map_sha256": file_sha(CONDITION_MAP),
        "routes": "routes.json",
        "routes_sha256": file_sha(RUN / "routes.json"),
        "macro_table": list(MACROS),
        "macro_table_sha256": digest(canonical(list(MACROS))),
        "codec_sha256": {name: file_sha(ROOT / name) for name in (
            "mc_rl/macros.py", "mc_rl/features.py", "mc_rl/skill_bc.py")},
        "conditions": {name: {key: info[key] for key in ("id", "status", "train_rows", "validation_rows")}
                       for name, info in dispatch.conditions.items()},
        "policy": "policy(obs, condition: str) -> float[33]",
        "observations": {"pov": "uint8[64,64,3]", "vec": "float32[67]", "mask": "bool[33]"},
        "fixes": {
            "table_recall": ("invalidate Manager table_anchor and SkillAgent table_pos on a "
                             "non-craft crafting_table gain; bounded reposition instead of "
                             "immediate re-place"),
            "table_clear": ("gathering next to a valid table repositions away before chopping"),
            "dig_truncate": ("dig_down stops mid-macro once depth >= depth_min; overshoot "
                             "truncates immediately"),
            "site_dig_veto": ("shelter/site effective mask vetoes dig_down and seal_above; "
                              "digging/sealing stay Manager rules"),
        },
        "trace_fields": ["seed", "episode_id", "macro_step", "tick_before", "tick_after",
                         "requested", "actual_condition", "action", "action_source",
                         "course_mask", "effective_mask", "fallback_reason", "progress",
                         "success", "failure", "pov", "pov_after", "dig_depth"],
    }


def binding():
    return {"contract_version": CONTRACT, "base_commit": BASE,
            "checkpoint_sha256": file_sha(WEIGHTS),
            "files": {**{name: file_sha(RUN / name) for name in ("routes.json",)},
                      **{name: file_sha(ROOT / name) for name in (
                          "mc_rl/survival_manager.py", "mc_rl/skill_agent.py",
                          "mc_rl/macros.py", "mc_rl/features.py", "mc_rl/skill_bc.py",
                          "scripts/phase1_2_manager.py")},
                      **{"dispatch.json": file_sha(DISPATCH),
                         "condition_map.json": file_sha(CONDITION_MAP)}}}


def freeze():
    dispatch, _ = material()
    write_json(RUN / "interface.json", interface(dispatch))
    write_json(RUN / "lock.json", binding())


def load_agent():
    dispatch, routes = material()
    if read_json(RUN / "lock.json") != binding():
        raise ValueError("current code, configs or weight differ from the M1.2 lock")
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
        batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    return SkillAgent(policy, dispatch=dispatch, routes=routes, detector=None)


def evaluate(kind):
    if kind != "mock":
        raise ValueError("M1.2 authorizes zero new game interaction; only --env mock is available")
    agent = load_agent()
    output = RUN / "eval" / kind
    output.mkdir(parents=True, exist_ok=True)
    lock = file_sha(RUN / "lock.json")
    spec = PROTOCOL[kind]
    result = episode(output, kind, spec["seeds"][0], spec["ticks_per_world"], 3250, agent, lock, None)
    if result["error"] or result["bc_macros"] < 2 or result["illegal_macros"]:
        raise ValueError("fixed-weight mock failed: " + str(result["error"]))
    if file_sha(WEIGHTS) != CHECKPOINT:
        raise ValueError("checkpoint changed during evaluation")
    print("mock ok", result["game_ticks"], "ticks", result["macro_decisions"], "macros",
          result["bc_macros"], "bc", flush=True)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "eval"))
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        evaluate(args.env)


if __name__ == "__main__":
    main()
