"""Before/after comparison for the 91031537 shelter/site no-progress loop."""

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mc_rl.features import snapshot
from mc_rl.macros import action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.skill_agent import plain_state
from mc_rl.skill_bc import read_json
from mc_rl.survival_manager import Decision, Memory, decide
from scripts.phase1_2_manager import RUN

REPLAY = ROOT / "runs/bc/phase1_3_manager/replay/seed_91031537.macros.jsonl.gz"
ROUTES = read_json(RUN / "routes.json")


def rows():
    with gzip.open(REPLAY, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def raw_at(pos):
    env = MockSurviveEnv(seed=502, action_repeat=8, privileged=False)
    raw = env.reset()
    env.close()
    raw["location_stats"].update(xpos=pos[0], ypos=pos[1], zpos=pos[2])
    return raw


def decide_once(raw, tick, memory, last_macro):
    basic = snapshot(raw)
    state = plain_state(raw, basic)
    state["pos"] = tuple(state[key] for key in ("x", "y", "z"))
    mask = action_mask(state)
    return decide(dict(tick=tick, clock="measured", episode=1, state=state, obs={"mask": mask},
                       last_macro=last_macro, task="survive_day", phase1_routes=ROUTES,
                       goal_hunting_supported=True), memory)


def main():
    trace = rows()
    stuck = [row for row in trace
             if row["requested"]["reason"] == "shelter_site_rule" and row["action"] == "forward_jump"]
    first = stuck[0]
    pos = tuple(first["state"]["pos"])
    raw = raw_at(pos)
    memory = Memory(episode=1, clock="measured")
    memory.tick = first["tick_before"] - 8
    memory.decisions = 1
    memory.last = Decision("shelter", "site", "shelter_site")
    memory.before = {"pos": pos, "crafting_table": 0.0}
    memory.site_anchor = pos
    memory.rejected_site = pos
    memory.planned_day = 0
    memory.phase_tick = memory.progress_tick = memory.skill_tick = first["tick_before"] - 8
    decisions = []
    for index in range(12):
        decision, memory = decide_once(raw, first["tick_before"] + index * 8, memory, "forward_jump")
        decisions.append({"skill": decision.skill_id, "phase": decision.phase_id, "reason": decision.reason})
    report = {
        "before": {"loop_macros": len(stuck), "first_tick": first["tick_before"],
                   "last_tick": stuck[-1]["tick_before"],
                   "action": "forward_jump", "reason": "shelter_site_rule"},
        "after": {"decisions": decisions, "bounded_exit": any(
            d["skill"] == "survival" for d in decisions),
            "relocation_recovery": any(d["reason"] == "shelter_relocate" for d in decisions),
            "reentered_old_loop": any(d["reason"] == "shelter_site_rule" for d in decisions)},
    }
    (ROOT / "runs/bc/phase1_3_manager/replay_compare.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
