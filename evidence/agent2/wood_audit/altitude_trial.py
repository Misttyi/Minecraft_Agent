"""Eight locked diagnostic arms; no weights, demos or formal evaluation seeds changed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.privileged import _build_handlers
from mc_rl.task_env import TaskEnv
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from minerl.herobraine.hero.handlers.agent.start import AgentStartPlacement

HERE = Path(__file__).resolve().parent


class Baseline(Expert):
    """Disable exactly the new altitude exception; other logic is identical."""
    def _safe_lower_wood_ground(self, state, priv):
        return False


def run(seed, condition):
    ref = (f"bc_{seed}_bc_student" if condition == "recovery"
           else f"ab_{seed}_normal_old")
    with np.load(HERE / "trials" / (ref + ".npz")) as f:
        record = json.loads(str(f["record"]))
    pose = record["spawn"]
    prefix = [r["actual"] for r in record["actions"][:record["trigger"]]]
    outputs = [HERE / "trials" / f"altitude_{seed}_{condition}_{arm}.npz"
               for arm in ("old", "new")]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Refusing to overwrite an existing experiment")

    class Spec(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [AgentStartPlacement(*pose)]

        def create_observables(self):
            return super().create_observables() + [c() for c in _build_handlers()]

    def factory(s):
        return SurviveDayWrapper(Spec(world_seed=s).make(), action_repeat=8, strip_reward=False)

    env = TaskEnv(factory, expert=Baseline(seed))

    def snap():
        s = env.state
        g = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
        return dict(t=int(s["ticks"]), pose=[s[k] for k in ("x", "y", "z", "yaw", "pitch")],
                    inv={k: s[k] for k in ("log", "planks", "stick", "crafting_table", "dirt")},
                    air=s["air"], life=s["life"], dy=s["dy"], light=s["light"], sky=s["sky"],
                    sky_light=s["sky_light"], stuck=s["stuck"],
                    foot=int(g[3, 10, 10]), ground=int(g[2, 10, 10]),
                    ray=env.priv.get("ray"), grid=hashlib.sha256(g.tobytes()).hexdigest())

    try:
        for arm, cls, dest in zip(("old", "new"), (Baseline, Expert), outputs):
            env.expert = cls(seed)
            obs = env.reset("survive_day", seed)
            states, observations, actions = [snap()], [obs], []
            grids = [np.asarray(env.priv["grid"]).copy()]
            end = "interrupted"
            try:
                while True:
                    i = len(actions)
                    q = env.expert_action()  # queried during prefix too, exactly as online DAgger
                    actual = prefix[i] if i < len(prefix) else q
                    assert obs["mask"][actual]
                    actions.append(dict(row=i, q=q, actual=actual,
                                        source="replayed_prefix" if i < len(prefix) else "online_expert",
                                        reason=dict(lower_ground=env.expert.lower_wood_ground,
                                                    altitude_danger=env.expert.in_danger(env.state),
                                                    target=env.expert.target)))
                    obs, _, done, _ = env.step(actual)
                    states.append(snap())
                    observations.append(obs)
                    grids.append(np.asarray(env.priv["grid"]).copy())
                    s = states[-1]
                    if done:
                        end = "death" if s["life"] <= 0 else "terminated"
                        break
                    if len(actions) > len(prefix):
                        if s["inv"]["log"] > states[len(prefix)]["inv"]["log"]:
                            end = "pickup"
                            break
                        if s["t"] - states[len(prefix)]["t"] >= 1600:
                            end = "window_end"
                            break
            finally:
                # Preserve partial evidence on runtime failure; do not classify it as game failure.
                n = len(states) - 1
                actions = actions[:n]
                np.savez_compressed(dest,
                    **{k: np.stack([o[k] for o in observations]) for k in obs},
                    grids=np.stack(grids), labels=[a["actual"] for a in actions],
                    record=json.dumps(dict(seed=seed, arm=arm, condition=condition,
                        spawn=pose, trigger=len(prefix) if n >= len(prefix) else None,
                        kind="miss" if condition == "recovery" else "normal", end=end,
                        reference=ref, task="survive_day", baseline="27df62c",
                        teacher_sha256=hashlib.sha256(Path("mc_rl/expert.py").read_bytes()).hexdigest(),
                        states=states, actions=actions)))
            print(dest.stem, end, s["t"] - states[len(prefix)]["t"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=("recovery", "normal"))
    p.add_argument("seeds", type=int, nargs="+")
    a = p.parse_args()
    for seed in a.seeds:
        assert seed in ((4110, 4112) if a.condition == "recovery" else (3955, 3958))
        run(seed, a.condition)
