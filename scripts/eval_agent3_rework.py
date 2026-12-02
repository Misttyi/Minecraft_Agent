"""Evaluate a frozen checkpoint on one task and seed using standard observations."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, as_batch, make_base_factory
from mc_rl.tasks import TASK_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--task", choices=TASK_NAMES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", choices=("mock", "minerl"), default="minerl")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    model, _ = load_checkpoint(str(args.checkpoint), device="cpu", upgrade=True)
    model.eval()
    env = TaskEnv(make_base_factory(args.env, privileged=False, action_repeat=8),
                  action_repeat=8, record=args.record, record_every=2, expert=None)
    started = time.monotonic()
    try:
        obs = env.reset(args.task, args.seed)
        finished = False
        with torch.no_grad():
            while not finished:
                action, _, _ = model.act(to_tensors(as_batch([obs]), "cpu"), deterministic=True)
                obs, _, finished, info = env.step(int(action[0]))
        episode = info["episode"]
        replay = None
        if args.record and env.frames:
            replay = save_replay(str(args.output.parent), args.output.stem, {
                "frames": np.stack(env.frames), "trace": env.trace,
                "episode": episode, "seed": args.seed,
            })
        result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha,
                  "environment": args.env, "action_repeat": 8, "deterministic": True,
                  "episode": episode, "replay": replay, "wall_seconds": round(time.monotonic() - started, 2)}
        pending = args.output.with_suffix(args.output.suffix + ".tmp")
        with pending.open("w", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        os.replace(pending, args.output)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
