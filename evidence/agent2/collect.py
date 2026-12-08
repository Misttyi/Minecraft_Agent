"""Collect complete natural episodes with the project TaskEnv, one file per world and task."""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "runs/demo/route3_fresh"
EVIDENCE = ROOT / "evidence/agent2"


def observed_factory(packet, observe_raw=None):
    """Read identity/health from the existing entity packet solely for replay verification."""
    from mc_rl.privileged import _build_handlers
    from survive_day.constants import MAX_EPISODE_STEPS
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper

    grid, base_entities, ray = _build_handlers()

    class Entities(base_entities):
        def from_hero(self, info):
            if observe_raw is not None:
                observe_raw(info)
            packet[:] = [
                dict(
                    id=str(e["id"]),
                    name=e["name"],
                    life=float(e["life"]),
                    x=float(e["x"]),
                    y=float(e["y"]),
                    z=float(e["z"]),
                )
                for e in info.get("priv_entities", [])
                if e.get("id") and e.get("name") in ("Cow", "Pig") and e.get("life") is not None
            ]
            return super().from_hero(info)

    class ObservedSpec(SurviveDayEnvSpec):
        def create_observables(self):
            return super().create_observables() + [grid(), Entities(), ray()]

    def factory(seed):
        env = SurviveDayWrapper(
            ObservedSpec(world_seed=seed).make(),
            action_repeat=8,
            strip_reward=False,
            max_episode_steps=MAX_EPISODE_STEPS,
        )

        from mc_rl.privileged import set_world_seed

        env.set_seed = lambda number: set_world_seed(env, number)
        return env

    return factory


def extras(env, packet):
    st = env.state
    priv = env.priv or {}
    names = ("cobblestone", "sealed", "air", "table_near", "dist", "raw_meat")
    frame = {k: float(st[k]) for k in names}
    if priv.get("grid") is not None:
        from mc_rl.privileged import grid_index

        if env.expert.task.name == "torch":
            frame["coal_contact"] = env.expert.coal_observation(st, priv, env.mem.last_macro)
            frame["local_coal_blocks"] = int(np.count_nonzero(priv["grid"] == 6))
        frame["overhead"] = [int(priv["grid"][grid_index(0, h, 0)]) for h in (2, 3, 4)]
    if env.mem.last_macro == "eat" and env.expert.meal_attempt:
        _, meat, food = env.expert.meal_attempt
        frame["meal_result"] = dict(meat_used=int(meat - st["meat"]), food_gain=float(st["food"] - food))
    frame.update(
        livestock=list(packet),
        remembered_prey=env.expert.sighting,
        shaft=env.expert.shaft_depth(st),
        table_pos=env.mem.table_pos,
        targets=priv.get("entities", []),
    )
    return frame


def record_episode(env, packet, obs, kind, folder, stem, marker, revision):
    seed = env.seed
    env.trace[-1].update(extras(env, packet))
    rows = {k: [] for k in ("labels", "pov", "vec", "mask")}
    done = False
    while not done:
        name = env.expert.act(env.state, env.priv, env.mem, env.tracker)
        index = MACROS.index(name)
        if not obs["mask"][index]:
            raise ValueError((stem, env.mem.ticks, name))
        for key in ("pov", "vec", "mask"):
            rows[key].append(obs[key].copy())
        rows["labels"].append(index)
        obs, _, done, info = env.step(index)
        env.trace[-1].update(extras(env, packet))
    ep = dict(info["episode"], teacher_sha256=revision)
    if kind == "minerl":
        np.savez_compressed(folder / (stem + ".npz"), **{k: np.stack(v) for k, v in rows.items()})
    save_replay(
        str(EVIDENCE if kind == "minerl" else folder),
        stem,
        dict(trace=env.trace, frames=np.stack(env.frames), episode=ep, seed=seed),
    )
    marker.write_bytes((json.dumps(ep) + "\n").encode("utf8"))
    print(stem, ep["success"], ep["survival_steps"], ep["score"], ep["milestones"], flush=True)


def collect(kind, seed, tasks, take=None):
    revision = hashlib.sha256((ROOT / "mc_rl/expert.py").read_bytes()).hexdigest()
    if take and not take.isalnum():
        raise ValueError("Use an alphanumeric take name")
    if seed in EVAL_SEEDS:
        raise ValueError("Official evaluation seed")
    packet = []
    factory = observed_factory(packet) if kind == "minerl" else make_base_factory(kind)
    env = TaskEnv(factory, expert=Expert(seed), record=True)
    folder = DATA if kind == "minerl" else EVIDENCE / "mock"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for task in tasks:
            stem = f"{task}_{seed}" + (f"_{take}" if take else "")
            marker = folder / (stem + ".jsonl")
            if marker.exists():
                continue
            obs = env.reset(task, seed)
            record_episode(env, packet, obs, kind, folder, stem, marker, revision)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("mock", "minerl"))
    p.add_argument("seed", type=int)
    p.add_argument("tasks", nargs="+")
    p.add_argument("--take", help="record a separate repeat without replacing the initial world")
    args = p.parse_args()
    collect(args.kind, args.seed, args.tasks, args.take)
