import copy
import gzip
import json
import unittest

import numpy as np

from mc_rl.features import snapshot
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.skill_agent import Dispatch, SkillAgent, plain_state
from mc_rl.skill_bc import read_json, route_mask
from mc_rl.survival_manager import decide
from scripts.phase1_1_manager import RUN, UPSTREAM_RUN, VOCAB
from survive_day.eval import AgentEnvView


class ManagerTests(unittest.TestCase):
    def rig(self, repeat=8, choice="forward", **inventory):
        env = MockSurviveEnv(seed=502, action_repeat=repeat, privileged=False)
        obs = env.reset()
        env.inv.update(inventory)
        obs["inventory"].update(inventory)
        view = AgentEnvView(env)
        routes = read_json(RUN / "routes.json")

        def policy(state, condition):
            self.assertEqual(state["pov"].shape, (64, 64, 3))
            self.assertEqual(state["vec"].dtype, np.float32)
            self.assertEqual(state["mask"].dtype, np.bool_)
            logits = np.zeros(len(MACROS))
            macro = choice(condition) if callable(choice) else choice
            logits[MACRO_INDEX[macro]] = 100
            return logits

        agent = SkillAgent(policy, dispatch=Dispatch.load(RUN / "dispatch_epoch04.json", condition_map=VOCAB),
                           routes=routes)
        self.addCleanup(env.close)
        return agent, env, obs, view

    def request(self, raw, routes, tick=0, **state_overrides):
        basic = snapshot(raw)
        state = plain_state(raw, basic)
        state.update(state_overrides)
        mask = action_mask({**basic, **state_overrides})
        return decide(dict(tick=tick, clock="measured", episode=1, state=state, obs={"mask": mask},
                           goal_hunting_supported=True, phase1_routes=routes, task="survive_day"), None)[0]

    def test_production_priority_resources(self):
        a, _, raw, _ = self.rig()
        cases = [
            ({"log": 0}, "wood_needed"),
            ({"log": 1}, "recipe_craft_planks"),
            ({"log": 2}, "recipe_craft_planks"),
            ({"log": 3}, "recipe_craft_planks"),
            ({"planks": 8, "stick": 0}, "recipe_craft_table"),
            ({"planks": 0, "crafting_table": 1}, "recipe_place_table"),
            ({"planks": 8, "stick": 0, "table_near": True}, "recipe_craft_stick"),
            ({"planks": 3, "stick": 2, "table_near": True}, "recipe_craft_pickaxe"),
            ({"planks": 2, "stick": 1, "table_near": True}, "recipe_craft_sword"),
            ({"planks": 3, "stick": 2, "table_offset": (0, 0, 6)}, "table_return"),
            ({"planks": 1, "stick": 2, "table_offset": (0, 0, 6)}, "wood_needed"),
            ({"planks": 1, "stick": 2, "log": 1, "table_offset": (0, 0, 6)}, "recipe_craft_planks"),
            ({"log": 1, "food": 5, "meat": 0}, "hunt_start"),
        ]
        for state, reason in cases:
            with self.subTest(state=state):
                self.assertEqual(self.request(raw, a.routes, **state).reason, reason)

    def test_actual_mock_production_and_two_wrong_actions_both_repeats(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                a, env, raw, view = self.rig(repeat, choice="sneak", log=3)
                for tick in range(0, 640, repeat):
                    action = a(raw, view, tick=tick)
                    raw, *_ = env.step(action)
                    if env.hand == "wooden_pickaxe":
                        a(raw, view, tick=tick + repeat, terminal=True)
                        break
                self.assertEqual(a.boundaries[0]["requested"].reason, "recipe_craft_planks")
                self.assertEqual(a.boundaries[1]["previous_result"]["failure_reason"], "expected_action_not_selected")
                self.assertEqual(a.boundaries[2]["action"], "craft_planks")
                self.assertEqual(a.boundaries[2]["source"], "controller")
                self.assertEqual(a.boundaries[3]["state"]["log"], 2)
                self.assertEqual(a.boundaries[3]["state"]["planks"], 4)
                self.assertEqual(a.boundaries[3]["requested"].reason, "recipe_craft_table")
                self.assertIsNotNone(a.mem.table_pos)
                self.assertGreater(env.inv["wooden_pickaxe"], 0)
                self.assertEqual(env.hand, "wooden_pickaxe")
                for row in a.boundaries[:-1]:
                    idx = MACRO_INDEX[row["action"]]
                    self.assertTrue(row["course_mask"][idx] and row["effective_mask"][idx])

    def test_two_ineffective_placements_relocate(self):
        a, _, raw, view = self.rig(choice="place_table", crafting_table=1)
        for tick in range(0, 97, 8):
            a(raw, view, tick=tick)
        self.assertEqual([row["action"] for row in a.boundaries[:2]], ["place_table"] * 2)
        recovery = [row for row in a.boundaries if row["requested"].reason == "table_reposition"]
        self.assertGreaterEqual(len(recovery), 4)
        self.assertIn("forward_jump", [row["action"] for row in recovery[:4]])
        self.assertFalse(any(row["evidence"]["table_pos"] for row in a.boundaries))

    def test_chop_threshold_allows_long_macro_and_recovers_at_144(self):
        a, _, raw, view = self.rig(choice="chop")
        for tick in range(0, 145, 8):
            a(raw, view, tick=tick)
        self.assertEqual([row["tick"] for row in a.boundaries], [0, 48, 96, 144])
        self.assertEqual(a.boundaries[-1]["requested"].reason, "gather_stalled")
        self.assertNotEqual(a.pending, "chop")

    def test_chop_with_horizontal_travel_does_not_trigger(self):
        a, _, raw, view = self.rig(choice="chop")
        for tick in range(0, 145, 8):
            raw["location_stats"]["xpos"] = tick / 150
            a(raw, view, tick=tick)
        self.assertEqual(a.pending, "chop")

    def test_alternating_camera_and_repeated_turns_are_bounded(self):
        for pattern in (("look_up", "look_down"), ("turn_left",)):
            with self.subTest(pattern=pattern):
                actions = iter(pattern * 120)
                a, _, raw, view = self.rig(choice=lambda _: next(actions))
                for tick in range(0, 448, 8):
                    a(raw, view, tick=tick)
                exhausted = next(row for row in a.boundaries if row["diagnostics"].get("macro_loop_exhausted"))
                rows = [row for row in a.boundaries
                        if row["requested"].reason == "macro_loop" and row["tick"] < exhausted["tick"]]
                self.assertEqual(len(rows), 8)
                self.assertEqual(exhausted["requested"].skill_id, "navigation")

    def test_site_wait_regression_from_frozen_replay(self):
        path = UPSTREAM_RUN / "eval/holdout/seed_91031397.macros.jsonl.gz"
        with gzip.open(path, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        waits = [row for row in rows if row["requested"]["phase_id"] == "site"
                 and row.get("source") == "bc" and row.get("action") == "sneak"]
        self.assertEqual(len(waits), 864)
        start = waits[0]
        a, _, raw, view = self.rig(choice="sneak")
        # Reuse the historical boundary; put air just below the proxy dry-site
        # gate to exercise the second wait branch without triggering air rescue.
        raw["location_stats"].update(can_see_sky=0, xpos=start["state"]["pos"][0],
                                     ypos=start["state"]["pos"][1], zpos=start["state"]["pos"][2])
        raw["life_stats"]["air"] = 290
        for i in range(4):
            a(raw, view, tick=max(10800, start["tick"]) + i * 8)
        self.assertEqual([row["action"] for row in a.boundaries[:2]], ["sneak"] * 2)
        # M1.3: repeated no-progress site waits now enter the bounded shelter
        # relocation recovery instead of a single fixed forward_jump.
        self.assertEqual(a.boundaries[2]["requested"].reason, "shelter_relocate")
        self.assertEqual(a.boundaries[2]["source"], "controller")
        self.assertEqual(a.boundaries[2]["action"], "turn_right_big")

    def test_shaft_seal_needs_stability_before_verify_and_hold(self):
        a, env, raw, view = self.rig(choice="sneak")
        env.pitch = raw["location_stats"]["pitch"] = 85.0
        for tick in range(10800, 12000, 8):
            action = a(raw, view, tick=tick)
            raw, *_ = env.step(action)
            if a.boundaries[-1]["requested"].reason == "night_sheltered":
                break
        phases = [row["requested"].phase_id for row in a.boundaries]
        self.assertIn("dig", phases)
        self.assertIn("seal", phases)
        self.assertIn("verify", phases)
        self.assertGreater(phases.index("verify"), phases.index("seal"))
        self.assertGreater(phases.index("hold_night"), phases.index("verify"))
        verified = a.boundaries[phases.index("verify")]
        self.assertGreaterEqual(verified["evidence"]["shade_count"], 2)

    def test_food_projection_thresholds_and_hunt_cutoffs(self):
        a, _, raw, _ = self.rig(log=1)
        for food in (20, 15, 5, None):
            for meat in (0, 1):
                with self.subTest(food=food, meat=meat):
                    obs = copy.deepcopy(raw)
                    obs["life_stats"]["food"] = food
                    obs["inventory"]["beef"] = meat
                    projected = plain_state(obs, snapshot(obs))
                    self.assertEqual(projected["food"], food)
                    self.assertEqual(projected["meat"], meat)
                    day = self.request(obs, a.routes, tick=10490)
                    evening = self.request(obs, a.routes, tick=10800)
                    if food in (15, 5):
                        self.assertEqual(day.skill_id, "food" if meat else "hunting")
                    else:
                        self.assertEqual(day.reason, "recipe_craft_planks")
                    self.assertEqual(evening.phase_id, "plan_dusk")
        raw["life_stats"]["food"] = 15
        self.assertNotEqual(self.request(raw, a.routes, tick=10500).skill_id, "hunting")
        self.assertFalse(route_mask("combat/retreat", np.ones(33, bool), a.routes)[MACRO_INDEX["attack"]])
        disabled_hunt = {**a.routes, "hunt": {**a.routes["hunt"], "attack": False}}
        self.assertFalse(route_mask("goal:hunting", np.ones(33, bool), disabled_hunt)[MACRO_INDEX["attack"]])
        self.assertTrue(route_mask("combat/engage", np.ones(33, bool), disabled_hunt)[MACRO_INDEX["attack"]])

    def test_new_routes_preempt_and_reset(self):
        for field, value, requested in (("air", 50, "recovery"), ("life", 15, "combat")):
            with self.subTest(field=field):
                a, env, raw, view = self.rig(repeat=1, choice="chop")
                a(raw, view, tick=0)
                self.assertTrue(a.queue)
                raw["life_stats"][field] = value
                a(raw, view, tick=1)
                self.assertEqual(a.boundaries[0]["interrupted"], "danger_preempted")
                self.assertEqual(a.boundaries[1]["requested"].skill_id, requested)
                if field == "air":
                    self.assertEqual(a.boundaries[1]["fallback_reason"], "emergency")
                    self.assertEqual(a.boundaries[1]["source"], "controller")
                a(env.reset(), AgentEnvView(env), tick=0)
                self.assertEqual(len(a.boundaries), 1)
                self.assertEqual(a.boundaries[0]["requested"].reason, "wood_needed")
                self.assertFalse(a.rule_memory.history)
                self.assertFalse(a.rule_memory.recovery_attempts)
                self.assertFalse(a._trial_calls)

    def test_continuing_hunt_yields_to_dusk(self):
        a, _, raw, view = self.rig(choice="attack")
        raw["life_stats"]["food"] = 15
        for tick in (10496, 10504, 10512, 10800, 10808):
            a(raw, view, tick=tick)
        requests = [row["requested"].reason for row in a.boundaries]
        self.assertEqual(requests[:2], ["hunt_start", "hunt_continue"])
        self.assertIn("dusk_commit", requests)
        self.assertEqual(a.routes["hunt"]["continue_until"], 11500)

    def test_meal_requires_same_meat_decrease_and_food_gain(self):
        for repeat in (1, 8):
            a, env, raw, view = self.rig(repeat, choice=lambda mode: "eat" if mode.endswith("/consume")
                                       else "equip_meat", beef=1)
            env.food = raw["life_stats"]["food"] = 5
            for tick in range(0, 96, repeat):
                action = a(raw, view, tick=tick)
                raw, *_ = env.step(action)
            meal = [row for row in a.boundaries if row["previous_macro"] == "eat"]
            self.assertTrue(any(row["previous_result"]["success"] for row in meal))
            self.assertEqual(env.inv["beef"], 0)
            self.assertGreater(env.food, 5)


if __name__ == "__main__":
    unittest.main()
