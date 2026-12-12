import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from mc_rl.features import snapshot
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.skill_agent import Dispatch, SkillAgent, plain_state
from mc_rl.skill_bc import read_json
from mc_rl.survival_manager import CONFIG, Decision, Memory, decide
from scripts.phase1_2_manager import CONDITION_MAP, DISPATCH, RUN
from survive_day.eval import AgentEnvView


ROOT = Path(__file__).resolve().parents[4]
REPLAY = ROOT / "runs/bc/phase1_3_manager/replay/seed_91031537.macros.jsonl.gz"


def read_gzip_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class M13Rig(unittest.TestCase):
    def raw(self, pos=(0.0, 64.0, 0.0), pitch=0.0, yaw=0.0, sky=1):
        env = MockSurviveEnv(seed=502, action_repeat=8, privileged=False)
        obs = env.reset()
        env.close()
        obs["location_stats"].update(xpos=pos[0], ypos=pos[1], zpos=pos[2],
                                     pitch=pitch, yaw=yaw, can_see_sky=sky)
        return obs

    def site_memory(self, pos=(0.0, 64.0, 0.0), tick=10800):
        memory = Memory(episode=1, clock="measured")
        memory.tick = tick - 8
        memory.decisions = 1
        memory.last = Decision("shelter", "site", "shelter_site")
        memory.before = {"pos": pos, "crafting_table": 0.0}
        memory.site_anchor = pos
        memory.rejected_site = pos
        memory.planned_day = 0
        memory.phase_tick = memory.progress_tick = memory.skill_tick = tick - 8
        return memory

    def context(self, raw, routes, tick, state_overrides, last_macro, memory):
        basic = snapshot(raw)
        state = plain_state(raw, basic)
        state.update(state_overrides)
        mask = action_mask({**basic, **state_overrides})
        return decide(dict(tick=tick, clock="measured", episode=1, state=state, obs={"mask": mask},
                           last_macro=last_macro, task="survive_day", phase1_routes=routes,
                           goal_hunting_supported=True), memory)

    def drive(self, pos, iterations, start_tick=10800):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=pos)
        memory = self.site_memory(pos=pos, tick=start_tick)
        decisions = []
        for index in range(iterations):
            decision, memory = self.context(raw, routes, start_tick + index * 8,
                                            {"pos": pos}, "forward_jump", memory)
            decisions.append(decision)
        return decisions, memory


class SiteNoProgressTests(M13Rig):
    def test_movement_without_horizontal_displacement_counts_failure(self):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=(0.0, 64.0, 0.0))
        memory = self.site_memory(pos=(0.0, 64.0, 0.0))
        decision, memory = self.context(raw, routes, 10800, {"pos": (0.0, 64.0, 0.0)},
                                        "forward_jump", memory)
        self.assertEqual(memory.site_move_failures, 1)
        self.assertNotEqual(decision.reason, "shelter_site_rule")

    def test_vertical_displacement_is_not_relocation(self):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=(0.0, 64.0, 0.0))
        memory = self.site_memory(pos=(0.0, 64.0, 0.0))
        # Only y changes (pure vertical bounce); x/z stay fixed.
        decision, memory = self.context(raw, routes, 10800, {"pos": (0.0, 58.0, 0.0)},
                                        "forward_jump", memory)
        self.assertEqual(memory.site_move_failures, 1)
        self.assertNotIn(decision.phase_id, ("dig", "seal"))

    def test_turning_does_not_clear_no_progress_history(self):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=(0.0, 64.0, 0.0))
        memory = self.site_memory(pos=(0.0, 64.0, 0.0))
        memory.site_move_failures = 2
        _, memory = self.context(raw, routes, 10800, {"pos": (0.0, 64.0, 0.0), "yaw": 30.0},
                                 "turn_right_big", memory)
        self.assertEqual(memory.site_move_failures, 2)

    def test_horizontal_relocation_clears_failures(self):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=(0.0, 64.0, 0.0))
        memory = self.site_memory(pos=(0.0, 64.0, 0.0))
        memory.site_move_failures = 2
        _, memory = self.context(raw, routes, 10800, {"pos": (1.5, 64.0, 0.0)},
                                 "forward", memory)
        self.assertEqual(memory.site_move_failures, 0)
        self.assertEqual(memory.site_anchor, (1.5, 64.0, 0.0))


class ShelterRelocationTests(M13Rig):
    def test_stuck_site_enters_recovery_then_bounded_exit(self):
        decisions, memory = self.drive(pos=(0.0, 64.0, 0.0), iterations=12)
        reasons = [d.reason for d in decisions]
        skills = [d.skill_id for d in decisions]
        self.assertIn("shelter_relocate", reasons)
        self.assertNotIn("shelter_site_rule", reasons)
        self.assertIn("survival", skills)
        self.assertTrue(memory.shelter_relocate_exhausted)

    def test_successful_relocation_allows_digging(self):
        routes = read_json(RUN / "routes.json")
        raw = self.raw(pos=(1.5, 64.0, 0.0))
        memory = self.site_memory(pos=(0.0, 64.0, 0.0))
        memory.site_move_failures = 2
        decision, memory = self.context(raw, routes, 10800, {"pos": (1.5, 64.0, 0.0)},
                                        "forward", memory)
        self.assertEqual(decision.skill_id, "shelter")
        self.assertEqual(decision.phase_id, "dig")
        self.assertEqual(memory.site_move_failures, 0)


class ReplayRegressionTests(M13Rig):
    def test_91031537_stuck_site_is_bounded_by_new_logic(self):
        rows = read_gzip_rows(REPLAY)
        stuck = [row for row in rows
                 if row["requested"]["reason"] == "shelter_site_rule"
                 and row["action"] == "forward_jump"]
        self.assertGreater(len(stuck), 50, "historical replay should contain the old stuck loop")
        # Seed the new logic at the first stuck boundary's position and replay the same
        # no-progress forward_jump actions; the new logic must escape to a bounded fallback.
        first = stuck[0]
        pos = tuple(first["state"]["pos"])
        decisions, memory = self.drive(pos=pos, iterations=12,
                                       start_tick=max(10800, first["tick_before"]))
        reasons = [d.reason for d in decisions]
        self.assertNotIn("shelter_site_rule", reasons)
        self.assertIn("shelter_relocate", reasons)
        self.assertIn("hold_night", [d.phase_id for d in decisions])


class MaskAndResetTests(M13Rig):
    def rig(self, repeat=8, choice="forward_jump"):
        env = MockSurviveEnv(seed=502, action_repeat=repeat, privileged=False)
        obs = env.reset()
        view = AgentEnvView(env)
        routes = read_json(RUN / "routes.json")

        def policy(state, condition):
            logits = np.zeros(len(MACROS))
            logits[MACRO_INDEX[choice]] = 100
            return logits

        agent = SkillAgent(policy, dispatch=Dispatch.load(DISPATCH, condition_map=CONDITION_MAP),
                           routes=routes)
        self.addCleanup(env.close)
        return agent, env, obs, view

    def test_mask_legality_repeat_and_reset(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                agent, env, raw, view = self.rig(repeat=repeat)
                for tick in range(0, 160, repeat):
                    action = agent(raw, view, tick=tick)
                    self.assertIsNotNone(action)
                    raw, _, _, _ = env.step(action)
                for row in agent.boundaries:
                    idx = MACRO_INDEX[row["action"]]
                    self.assertTrue(row["course_mask"][idx])
                    self.assertTrue(row["effective_mask"][idx])
                agent(env.reset(), AgentEnvView(env), tick=0)
                self.assertEqual(len(agent.boundaries), 1)
                self.assertIsNone(agent.rule_memory.site_anchor)
                self.assertEqual(agent.rule_memory.site_move_failures, 0)
                self.assertFalse(agent.rule_memory.shelter_relocate_exhausted)


if __name__ == "__main__":
    unittest.main()
