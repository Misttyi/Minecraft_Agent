"""Paired development diagnostics only. Never writes training weights or the BC manifests."""

import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, as_batch
from mc_rl.macros import MACROS
from mc_rl.privileged import _build_handlers
from .candidate import Candidate, RecoveryCandidate
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from minerl.herobraine.hero.handlers.agent.start import AgentStartPlacement

HERE = Path(__file__).resolve().parent
SHA = "88cc9b17e10f88d98c2ca33dc3d8c27db64fa979718ea3d28bf6e794fcd21ccc"
POSE = {3955: [-260.5326651217715, 69, 248.49957779162287, 30, 0], 3958: [245.5, 63, 246.5, 60, 15]}


def experiment(seed, mode, weight):
    slot = {}
    model = None
    if mode.startswith("bc"):
        import torch
        from mc_rl.models import load_checkpoint, to_tensors

        assert hashlib.sha256(weight.read_bytes()).hexdigest() == SHA
        torch.set_num_threads(1)
        model = load_checkpoint(weight, "cpu")[0].eval()

    class Spec(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [AgentStartPlacement(*slot["pose"])] if "pose" in slot else []

        def create_observables(self):
            return super().create_observables() + [c() for c in _build_handlers()]

    def factory(s):
        spec = Spec(world_seed=s)
        slot["spec"] = spec
        return SurviveDayWrapper(spec.make(), action_repeat=8, strip_reward=False)

    env = TaskEnv(factory, expert=Expert(seed))
    out = HERE / "trials"
    out.mkdir(exist_ok=True)

    def snap():
        st = env.state
        g = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
        return dict(
            t=int(st["ticks"]),
            pose=[st[k] for k in ("x", "y", "z", "yaw", "pitch")],
            inv={k: st[k] for k in ("log", "planks", "stick", "crafting_table", "dirt")},
            air=st["air"],
            life=st["life"],
            foot=int(g[3, 10, 10]),
            ground=int(g[2, 10, 10]),
            ray=env.priv.get("ray"),
            grid=hashlib.sha256(g.tobytes()).hexdigest(),
        )

    try:
        if mode.startswith("bc"):
            if mode in ("bc_near", "bc_live"):
                ref = "student" if seed == 4110 else "expert"
                with np.load(out / f"bc_{seed}_bc_{ref}.npz") as saved:
                    anchor = json.loads(str(saved["record"]))
                j = next(
                    i
                    for i, a in enumerate(anchor["actions"])
                    if MACROS[a["actual"]] == "chop"
                    and (anchor["states"][i]["ray"] or {}).get("type") == "log"
                    and (anchor["states"][i]["ray"] or {}).get("distance", 99) <= 4
                )
                slot["pose"] = anchor["states"][j]["pose"]
            if mode in ("bc_again", "bc_prefix"):
                with np.load(out / f"bc_{seed}_bc_student.npz") as saved:
                    anchor = json.loads(str(saved["record"]))
                slot["pose"] = anchor["spawn"]
                if mode == "bc_prefix":
                    at = next(
                        i for i in range(1, len(anchor["states"])) if anchor["states"][i]["inv"]["log"] > 0
                    )
                    logged = [a["actual"] for a in anchor["actions"][:at]]
            env.reset("survive_day", seed)
            if "pose" not in slot:
                slot["pose"] = snap()["pose"]
            slot["spec"].agent_start = [[AgentStartPlacement(*slot["pose"])]]
            arms = [("expert", "bc")] if mode == "bc_live" else [("student", "bc"), ("expert", "bc")]
        else:
            slot["pose"] = POSE[seed]
            arms = [
                (a, c)
                for c in ("miss", "normal")
                for a in (("gated",) if mode == "gated" else ("old", "candidate"))
            ]
        prefix = None
        for arm, condition in arms:
            env.expert = ({"candidate": Candidate, "gated": RecoveryCandidate}.get(arm, Expert))(seed)
            obs = env.reset("survive_day", seed)
            obslist = [obs]
            states = [snap()]
            actions = []
            streak = 0
            trigger = None
            kind = None
            end = "prefix_limit"
            while True:
                i = len(actions)
                s = states[-1]
                q = env.expert_action()
                if mode.startswith("bc"):
                    with torch.no_grad():
                        bi = int(model.act(to_tensors(as_batch([obs]), "cpu"), deterministic=True)[0].item())
                    if trigger is None and arm == "expert" and prefix is not None and i == len(prefix):
                        trigger = i
                        kind = student_kind
                    if mode == "bc_prefix" and i < len(logged):
                        actual = logged[i]
                        source = "replayed_student"
                    elif arm == "expert" and trigger is None and prefix is not None and i < len(prefix):
                        actual = prefix[i]
                        source = "replayed_student"
                    elif trigger is not None and arm == "expert":
                        actual = q
                        source = "online_expert"
                    else:
                        actual = bi
                        source = "student"
                else:
                    seq = (
                        ["turn_right_big", "turn_right_big", "attack", "attack"]
                        if condition == "miss"
                        else ["noop"] * 4
                    )
                    if i < 4:
                        actual = MACROS.index(seq[i])
                        source = "setup"
                    else:
                        actual = q
                        source = arm
                    if i == 4:
                        trigger = i
                        kind = condition
                    bi = None
                assert obs["mask"][actual]
                obs, _, done, _ = env.step(actual)
                ss = snap()
                obslist.append(obs)
                states.append(ss)
                actions.append(
                    dict(
                        row=i,
                        q=q,
                        actual=actual,
                        bc=bi,
                        source=source,
                        reason=getattr(getattr(env.expert, "lesson", None), "audit", {}).copy(),
                    )
                )
                ray = s["ray"] or {}
                miss = (
                    MACROS[actual] in ("attack", "chop")
                    and (ray.get("type") != "log" or ray.get("distance", 99) > 4)
                    and s["inv"]["log"] == ss["inv"]["log"]
                    and s["grid"] == ss["grid"]
                )
                streak = streak + 1 if miss else 0
                if mode == "bc_prefix" and i + 1 == len(logged) and not ss["inv"]["log"] > s["inv"]["log"]:
                    end = "unmatched_reference"
                    break
                if (
                    mode.startswith("bc")
                    and (arm == "student" or mode == "bc_live")
                    and trigger is None
                    and (mode != "bc_prefix" or i + 1 == len(logged))
                ):
                    if (mode == "bc" and streak >= 2) or ss["inv"]["log"] > s["inv"]["log"]:
                        trigger = i + 1
                        kind = "miss" if mode == "bc" and streak >= 2 else "first_log"
                if done:
                    end = "death" if ss["life"] <= 0 else "terminated"
                    break
                if trigger is not None and len(actions) > trigger:
                    if ss["inv"]["log"] > states[trigger]["inv"]["log"]:
                        end = "pickup"
                        break
                    if ss["t"] - states[trigger]["t"] >= 1600:
                        end = "window_end"
                        break
                if trigger is None and ss["t"] >= 2400:
                    break
            if mode.startswith("bc") and arm == "student" and trigger is not None:
                prefix = [a["actual"] for a in actions[:trigger]]
                student_kind = kind
            name = f"{mode}_{seed}_{condition}_{arm}"
            np.savez_compressed(
                out / (name + ".npz"),
                **{k: np.stack([r[k] for r in obslist]) for k in obslist[0]},
                labels=[a["actual"] for a in actions],
                record=json.dumps(
                    dict(
                        seed=seed,
                        arm=arm,
                        condition=condition,
                        spawn=slot["pose"],
                        kind=kind,
                        trigger=trigger,
                        end=end,
                        states=states,
                        actions=actions,
                    )
                ),
            )
            print(name, trigger, kind, end, ss["t"], flush=True)
            if mode.startswith("bc") and arm == "student" and prefix is None:
                break
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("bc", "bc_again", "bc_prefix", "bc_near", "bc_live", "ab", "gated"))
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--weight", type=Path)
    a = p.parse_args()
    for s in a.seeds:
        experiment(s, a.mode, a.weight)
