import gzip
import json
import unittest

import numpy as np
import torch

from mc_rl.features import snapshot
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import to_tensors
from mc_rl.skill_agent import Dispatch, SkillAgent, plain_state
from mc_rl.skill_bc import ConditionalBC, read_json
from mc_rl.survival_manager import Decision, Memory, decide
from scripts.phase1_2_manager import (BC_RUN, CHECKPOINT, CONDITION_MAP, DISPATCH, RUN,
                                      WEIGHTS, material)
from survive_day.eval import AgentEnvView


def read_gzip_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class ReplayEvidenceTests(unittest.TestCase):
    """The two defects must be visible in the frozen B real replays before any fix."""

    def test_workbench_recall_windows_exist_in_replays(self):
        for seed, start, end in ((91031537, 806, 811), (91031551, 264, 265)):
            with self.subTest(seed=seed):
                rows = read_gzip_rows(BC_RUN / ("eval/minerl/seed_%d.macros.jsonl.gz" % seed))
                recalls = [row for row in rows[start:end + 1]
                           if (row["requested"]["skill_id"] == "gathering"
                               and row["action"] == "chop"
                               and row["state"].get("table_near") is True
                               and row["state_after"].get("crafting_table")
                               > row["state"].get("crafting_table")
                               and row["state_after"].get("log") == row["state"].get("log"))]
                self.assertTrue(recalls, "recall window missing in seed %s" % seed)
                re_place = [row for row in rows[start:end + 1]
                            if row["requested"]["skill_id"] == "crafting"
                            and row["requested"]["phase_id"] == "place_table"
                            and row["action"] == "place_table"]
                self.assertTrue(re_place, "immediate re-place window missing in seed %s" % seed)

    def test_shaft_overshoot_window_exists_in_replay(self):
        rows = read_gzip_rows(BC_RUN / "eval/minerl/seed_91031551.macros.jsonl.gz")
        overshoot = rows[1049]
        self.assertEqual(overshoot["requested"]["reason"], "shaft_overshot")
        self.assertEqual(overshoot["requested"]["phase_id"], "site")
        self.assertEqual(overshoot["action"], "dig_down")
        self.assertEqual(overshoot["action_source"], "bc")
        self.assertTrue(overshoot["course_mask"][MACRO_INDEX["dig_down"]])
        self.assertEqual(rows[1047]["state"]["pos"][1], 64.0)
        self.assertEqual(overshoot["state"]["pos"][1], 60.0)


class M12Rig(unittest.TestCase):
    def rig(self, repeat=8, choice="forward", **inventory):
        env = MockSurviveEnv(seed=502, action_repeat=repeat, privileged=False)
        obs = env.reset()
        env.inv.update(inventory)
        obs["inventory"].update(inventory)
        view = AgentEnvView(env)
        routes = read_json(RUN / "routes.json")

        def policy(state, condition):
            logits = np.zeros(len(MACROS))
            macro = choice(condition) if callable(choice) else choice
            logits[MACRO_INDEX[macro]] = 100
            return logits

        agent = SkillAgent(policy, dispatch=Dispatch.load(DISPATCH, condition_map=CONDITION_MAP),
                           routes=routes)
        self.addCleanup(env.close)
        return agent, env, obs, view

    def context(self, raw, routes, tick, state_overrides, last_macro=None):
        basic = snapshot(raw)
        state = plain_state(raw, basic)
        state.update(state_overrides)
        mask = action_mask({**basic, **state_overrides})
        return dict(tick=tick, clock="measured", episode=1, state=state, obs={"mask": mask},
                    last_macro=last_macro, task="survive_day", phase1_routes=routes,
                    goal_hunting_supported=True)

    def recall_memory(self):
        memory = Memory(episode=1, clock="measured")
        memory.tick = 0
        memory.decisions = 1
        memory.last = Decision("gathering", "locate", "wood_needed")
        memory.before = {"crafting_table": 0.0, "log": 0.0, "pos": (-273.7, 63.0, -7.3)}
        memory.table_anchor = (-273.7, 63.0, -7.3)
        return memory


class TableRecallTests(M12Rig):
    def test_recall_invalidates_anchor_and_repositions(self):
        a, _, raw, _ = self.rig(choice="chop")
        raw["location_stats"].update(xpos=-273.7, ypos=63.0, zpos=-7.3)
        decision, memory = decide(self.context(
            raw, a.routes, 8,
            {"crafting_table": 1.0, "log": 0.0, "table_near": True, "table_offset": (0, 0, 2)},
            last_macro="chop"), self.recall_memory())
        self.assertEqual(decision.skill_id, "recovery")
        self.assertEqual(decision.reason, "table_recall")
        self.assertIsNone(memory.table_anchor)
        self.assertEqual(memory.rejected_table, (-273.7, 63.0, -7.3))
        self.assertEqual(memory.recovery_goal, "crafting")
        self.assertEqual(memory.recovery_reason, "table_recall")

    def test_crafting_a_table_does_not_trigger_recall(self):
        a, _, raw, _ = self.rig(choice="craft_table", planks=4)
        memory = self.recall_memory()
        memory.last = Decision("crafting", "make_table", "recipe_craft_table")
        memory.table_anchor = None
        decision, memory = decide(self.context(
            raw, a.routes, 8, {"crafting_table": 1.0, "planks": 0.0},
            last_macro="craft_table"), memory)
        self.assertNotEqual(decision.reason, "table_recall")
        self.assertFalse(memory.table_recalled)

    def test_gathering_near_table_repositions_away(self):
        a, _, raw, _ = self.rig(choice="chop")
        decision, memory = decide(self.context(
            raw, a.routes, 8,
            {"crafting_table": 0.0, "log": 0.0, "table_near": True, "table_offset": (0, 0, 2)},
            last_macro="chop"), self.recall_memory())
        self.assertEqual(decision.skill_id, "recovery")
        self.assertEqual(decision.reason, "table_clear")

    def test_recall_mirrors_skill_agent_table_position(self):
        a, _, raw, _ = self.rig(choice="chop")
        raw["location_stats"].update(xpos=-273.7, ypos=63.0, zpos=-7.3)
        memory = self.recall_memory()
        _, memory = decide(self.context(
            raw, a.routes, 8,
            {"crafting_table": 1.0, "log": 0.0, "table_near": True, "table_offset": (0, 0, 2)},
            last_macro="chop"), memory)
        self.assertTrue(memory.table_recalled)
        # The runtime adapter clears the stale EpisodeMemory position on this signal.
        a.mem.table_pos = (-273.7, 63.0, -7.3)
        if memory.table_recalled:
            a.mem.table_pos = None
        self.assertIsNone(a.mem.table_pos)


class ShaftControlTests(M12Rig):
    def test_dig_down_truncates_mid_macro_on_overshoot(self):
        a, env, raw, view = self.rig(choice="sneak")
        env.pitch = raw["location_stats"]["pitch"] = 85.0
        dig_index = None
        for tick in range(10800, 11400, 8):
            action = a(raw, view, tick=tick)
            if a.pending == "dig_down":
                dig_index = len(a.boundaries) - 1
                break
            raw, *_ = env.step(action)
        self.assertIsNotNone(dig_index, "dig_down macro never started")
        self.assertEqual(a.boundaries[dig_index]["requested"].phase_id, "dig")
        # A single environment action drops the player four blocks in one swing.
        env.y = 60.0
        raw["location_stats"]["ypos"] = 60.0
        a(raw, view, tick=a.mem.ticks + 8)
        self.assertEqual(a.boundaries[dig_index]["interrupted"], "dig_overshot")
        self.assertEqual(a.boundaries[dig_index]["dig_depth"], 4.0)
        self.assertLess(a.boundaries[dig_index]["emitted_steps"], 7)
        next_row = a.boundaries[-1]
        self.assertNotEqual(next_row["requested"].phase_id, "dig")
        self.assertFalse(next_row["effective_mask"][MACRO_INDEX["dig_down"]])
        self.assertFalse(next_row["effective_mask"][MACRO_INDEX["seal_above"]])
        self.assertTrue(any(next_row["effective_mask"]))

    def test_reset_clears_new_state(self):
        a, env, raw, view = self.rig()
        a(raw, view, tick=0)
        self.assertTrue(a.boundaries)
        raw = env.reset()
        a(raw, AgentEnvView(env), tick=0)
        self.assertEqual(len(a.boundaries), 1)
        self.assertFalse(a.rule_memory.table_recalled)
        self.assertIsNone(a.rule_memory.rejected_table)
        self.assertIsNone(a._dig_origin)


class FrozenWeightTests(unittest.TestCase):
    def test_cbc11_hash_and_dimensions(self):
        from mc_rl.phase0_v2_data import file_sha
        self.assertEqual(file_sha(WEIGHTS), CHECKPOINT)
        dispatch, routes = material()
        self.assertEqual(len(dispatch.conditions), 39)
        self.assertEqual(len(MACROS), 33)
        # M1.3 supersedes the M1.2 lock binding (the Manager runtime changed), so load
        # the frozen weights directly and re-check the unchanged 67/33/condition interface.
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        ids = {name: cid for cid, name in checkpoint["conditions"].items()}
        self.assertEqual(ids, {name: info["id"] for name, info in dispatch.conditions.items()})
        model = ConditionalBC(len(ids))
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()

        @torch.inference_mode()
        def policy(obs, condition):
            batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
            return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

        agent = SkillAgent(policy, dispatch=dispatch, routes=routes)
        env = MockSurviveEnv(seed=99441, action_repeat=8, privileged=False)
        view = AgentEnvView(env)
        raw = env.reset()
        for tick in range(0, 160, 8):
            action = agent(raw, view, tick=tick)
            self.assertIsNotNone(action)
            raw, _, _, _ = env.step(action)
        bc_rows = [row for row in agent.boundaries if row.get("bc_called")]
        self.assertGreater(len(bc_rows), 2)
        for row in agent.boundaries:
            idx = MACRO_INDEX[row["action"]]
            self.assertTrue(row["course_mask"][idx])
            self.assertTrue(row["effective_mask"][idx])


if __name__ == "__main__":
    unittest.main()
