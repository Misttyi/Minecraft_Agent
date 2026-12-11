"""Offline contract, rules, and lifecycle tests. Mock outcomes are diagnostic only."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mc_rl.features import APPENDED_MEAT_ITEMS, MEAT_ITEMS, snapshot, vectorize
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask, expand
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.phase0_v2_data import (ANIMAL_MEAT, COLUMN_NAMES, LEGACY_COLUMNS, V1_SHA256,
                                  legacy_candidate, mask_logits, native_row, schema, validate_arrays)
from mc_rl.skill_agent import CONTROL_ONLY, Dispatch, SkillAgent, plain_state, pov_signals
from mc_rl.survival_manager import CONFIG, Decision, Memory, decide
from mc_rl.tasks import TASK_INDEX


class EvaluatorView:
    """The course AgentEnvView surface, without importing MineRL."""
    __slots__ = ("action_space", "action_repeat")

    def __init__(self, env):
        self.action_space, self.action_repeat = env.action_space, env.action_repeat


def mock_state(**inventory):
    env = MockSurviveEnv(privileged=False)
    env.reset()
    env.inv.update(inventory)
    return env, snapshot(env._obs())


def sample(task="survive_day", macro="forward", **inventory):
    env, state = mock_state(**inventory)
    return {
        "pov": env._obs()["pov"][None],
        "vec": vectorize(state, TASK_INDEX[task])[None],
        "mask": action_mask(state)[None],
        "labels": np.asarray([MACRO_INDEX[macro]], dtype=np.int64),
    }


class DataTests(unittest.TestCase):
    def test_named_67_layout_and_new_hand_other_slot(self):
        self.assertEqual(len(COLUMN_NAMES), 67)
        self.assertEqual(tuple(x.split(".")[1] for x in COLUMN_NAMES[61:]), APPENDED_MEAT_ITEMS)
        self.assertEqual(APPENDED_MEAT_ITEMS,
                         ("mutton", "chicken", "cooked_mutton", "cooked_chicken", "rabbit", "cooked_rabbit"))
        env, _ = mock_state(**dict(zip(APPENDED_MEAT_ITEMS, range(1, 7))))
        for item in APPENDED_MEAT_ITEMS:
            env.hand = item
            state = snapshot(env._obs())
            self.assertEqual(state["hand"], item)
            vector = vectorize(state, TASK_INDEX["combat"])
            self.assertEqual(vector[COLUMN_NAMES.index("hand.other")], 1)
            np.testing.assert_allclose(vector[61:], np.log1p(range(1, 7)) / 3)
        self.assertEqual(len(schema()["macros"]), len(MACROS))
        self.assertEqual(len(schema()["skill_phase_pairs"]), 35)

    def test_invalid_layout_task_label_and_mask(self):
        data = sample("hunt")
        validate_arrays(data, "hunt")
        with self.assertRaises(ValueError):
            validate_arrays(data, "survive_day")
        wrong = list(COLUMN_NAMES)
        wrong[61], wrong[62] = wrong[62], wrong[61]
        with self.assertRaises(ValueError):
            validate_arrays(data, "hunt", wrong)
        for mutation in ("empty_mask", "masked_action", "out_of_range", "wrong_dtype"):
            with self.subTest(mutation=mutation):
                changed = deepcopy(data)
                if mutation == "empty_mask":
                    changed["mask"][:] = False
                if mutation == "masked_action":
                    changed["mask"][0, changed["labels"][0]] = False
                if mutation == "out_of_range":
                    changed["labels"][0] = 33
                if mutation == "wrong_dtype":
                    changed["vec"] = changed["vec"].astype(np.float64)
                with self.assertRaises(ValueError):
                    validate_arrays(changed, "hunt")

    def test_legacy_only_proven_masks_enter_candidates(self):
        for args, expected in (({"beef": 1}, "legacy_conservative_mask"),
                               ({}, "legacy_conservative_mask")):
            data = sample(**args)
            data["vec"] = data["vec"][:, :61]
            mapped, reasons = legacy_candidate(data, "survive_day", columns=LEGACY_COLUMNS,
                                               verified_sha256=V1_SHA256)
            self.assertEqual(reasons, [expected])
            np.testing.assert_array_equal(mapped["vec"][:, :61], data["vec"])
            self.assertFalse(mapped["vec"][:, 61:].any())
        data = sample(macro="dig_down", beef=1)
        data["vec"] = data["vec"][:, :61]
        self.assertEqual(legacy_candidate(data, "survive_day", columns=LEGACY_COLUMNS,
                                          verified_sha256=V1_SHA256)[1], ["legacy_conservative_mask"])
        with self.assertRaises(ValueError):
            legacy_candidate(data, "survive_day", columns=LEGACY_COLUMNS, verified_sha256="wrong")

    def test_legacy_preserves_proven_label_without_opening_unknown_bits(self):
        data = sample(macro="forward")
        data["vec"] = data["vec"][:, :61].copy()
        data["vec"][0, COLUMN_NAMES.index("hand.air")] = 0
        data["vec"][0, COLUMN_NAMES.index("hand.other")] = 1
        data["mask"][0, MACRO_INDEX["equip_meat"]] = True
        mapped, reasons = legacy_candidate(data, "survive_day", columns=LEGACY_COLUMNS,
                                           verified_sha256=V1_SHA256)
        self.assertEqual(reasons, ["legacy_conservative_mask"])
        self.assertFalse(mapped["mask"][0, MACRO_INDEX["equip_meat"]])
        self.assertFalse(np.any(mapped["mask"] & ~data["mask"]))

    def test_native_recomputes_features_and_mask(self):
        env, state = mock_state(chicken=3, rabbit=2)
        vec, mask = vectorize(state, TASK_INDEX["hunt"]), action_mask(state)
        pov = env._obs()["pov"]
        native_row(pov, vec, mask, MACRO_INDEX["forward"], state, "hunt")
        changed = vec.copy()
        changed[61], changed[62] = changed[62], changed[61]
        with self.assertRaises(ValueError):
            native_row(pov, changed, mask, MACRO_INDEX["forward"], state, "hunt")
        changed = mask.copy()
        changed[MACRO_INDEX["eat"]] = True
        with self.assertRaises(ValueError):
            native_row(pov, vec, changed, MACRO_INDEX["forward"], state, "hunt")

    def test_official_cnn_without_updates_and_differentiable_mask(self):
        import torch
        from mc_rl.models import ActorCritic, to_tensors

        torch.set_num_threads(1)
        data = sample()
        obs = to_tensors(data, "cpu")
        cnn = ActorCritic(67, 33).eval()
        with torch.no_grad():
            logits, value = cnn(obs)
        self.assertEqual(tuple(logits.shape), (1, 33))
        self.assertEqual(tuple(value.shape), (1,))
        self.assertTrue(torch.isneginf(mask_logits(logits, obs["mask"])[~obs["mask"]]).all())
        with self.assertRaises(ValueError):
            mask_logits(logits, torch.zeros_like(obs["mask"]))


class MeatTests(unittest.TestCase):
    def test_equipment_and_actual_mock_meals_for_ten_meats(self):
        for item in MEAT_ITEMS:
            with self.subTest(item=item):
                env, _ = mock_state(**{item: 2})
                agent = SkillAgent()
                view = EvaluatorView(env)
                env.food = 12
                observation = env._obs()
                while env.ticks < 16 + 40:
                    action = agent(observation, view)
                    observation, _, done, _ = env.step(action)
                    self.assertFalse(done)
                agent(observation, view, terminal=True)
                self.assertEqual(agent.macros, ["equip_meat", "eat"])
                self.assertEqual(env.hand, item)
                self.assertEqual(env.inv[item], 1)
                self.assertGreater(env.food, 12)
                self.assertTrue(agent.boundaries[-1]["previous_result"]["success"])

    def test_full_empty_stale_hand_and_cooked_priority(self):
        env, _ = mock_state(mutton=1, cooked_rabbit=1)
        env.hand = "beef"
        state = snapshot(env._obs())
        self.assertEqual(state["meat"], 2)
        self.assertEqual((state["raw_meat"], state["cooked"]), (1, 1))
        mask = action_mask(state)
        self.assertFalse(mask[MACRO_INDEX["eat"]])
        self.assertTrue(mask[MACRO_INDEX["equip_meat"]])
        self.assertEqual(expand("equip_meat", state, 8)[0]["equip"], "cooked_rabbit")
        env.hand = "cooked_rabbit"
        self.assertFalse(action_mask(snapshot(env._obs()))[MACRO_INDEX["eat"]])
        env.inv.update(mutton=0, cooked_rabbit=0)
        env.food = 5
        self.assertFalse(action_mask(snapshot(env._obs()))[MACRO_INDEX["equip_meat"]])

    def test_five_smelt_recipes(self):
        for raw in ANIMAL_MEAT.values():
            env, state = mock_state(**{raw: 1, "coal": 1})
            state["furnace_near"] = 1
            self.assertTrue(action_mask(state)[MACRO_INDEX["smelt_meat"]])
            self.assertEqual(expand("smelt_meat", state, 8)[-1]["nearbySmelt"], "cooked_" + raw)

    def test_eating_requires_same_inventory_item_and_food_increase(self):
        env, _ = mock_state(beef=1, rabbit=1)
        env.hand, env.food = "rabbit", 12
        raw = env._obs()
        state = plain_state(raw, snapshot(raw))
        ctx = {"episode": 1, "clock": "measured", "tick": 0, "state": state,
               "obs": {"mask": action_mask(snapshot(raw))}}
        first, memory = decide(ctx, None)
        self.assertEqual(first.phase_id, "consume")
        for changed in (dict(state, beef=0, meat=1, food=15),
                        dict(state, rabbit=0, meat=1)):
            _, end = decide(dict(ctx, state=changed, tick=40, last_macro="eat"), memory)
            self.assertFalse(end.outcome["progress"])
            self.assertIsNone(end.outcome["success"])


class RuleTests(unittest.TestCase):
    def drive(self, state_updates=(), masked_attack=False, species=None, memory=None, start=0):
        env, _ = mock_state()
        result = []
        for i, updates in enumerate(state_updates):
            raw = env._obs()
            state = plain_state(raw, snapshot(raw))
            state.update(food=12, pos=(0.5 + i * 0.5, 64, 0.5), **updates)
            mask = action_mask(snapshot(raw))
            if masked_attack:
                mask[MACRO_INDEX["attack"]] = False
            d, memory = decide({"episode": 1, "clock": "measured", "tick": start + i * 8,
                                "obs": {"mask": mask}, "state": state,
                                "hunt_window_supported": True, "hunt_strike_species": {species},
                                "last_macro": "forward" if i else None}, memory)
            result.append((d, memory))
        return result

    def test_hunt_closed_by_default_and_switches_independent(self):
        sight = {"prey": True, "prey_species": "Rabbit", "same_target": True,
                 "prey_aimed": True, "target_range": 1.5}
        self.assertNotEqual(self.drive([sight], species="Rabbit")[0][0].skill_id, "hunting")
        with patch.dict(CONFIG, enable_hunt_find=True, enable_hunt_strike=True, enable_hostile_engagement=False):
            self.assertEqual(self.drive([sight, sight], species="Rabbit")[-1][0].phase_id, "strike")
            hostile = {"threat": True, "combat_range": 1., "hand": "wooden_sword"}
            self.assertEqual(self.drive([hostile])[0][0].phase_id, "retreat")
        with patch.dict(CONFIG, enable_hunt_find=True, enable_hunt_strike=False, enable_hostile_engagement=True):
            self.assertEqual(self.drive([sight, sight], species="Rabbit")[-1][0].phase_id, "approach")
            self.assertEqual(self.drive([hostile])[0][0].phase_id, "engage")

    def test_five_diagnostic_rgb_sequences_use_only_adjacent_images(self):
        species = list(ANIMAL_MEAT)
        blank = np.zeros((64, 64, 3), dtype=np.uint8)

        def marker_detector(current, previous):
            # Artificial class marker and box size. This fixture is never an online detector.
            code = current[32, 32, 0]
            if code == 0:
                return {"prey": False}
            width = np.count_nonzero(current[32, :, 0])
            return {"prey": True, "prey_species": species[code - 1],
                    "same_target": previous is not None and previous[32, 32, 0] == code,
                    "target_range": 16 / width, "prey_aimed": True}

        for i, animal in enumerate(species, 1):
            with self.subTest(animal=animal):
                far, near = blank.copy(), blank.copy()
                far[30:34, 30:34, 0] = i
                near[28:36, 28:36, 0] = i
                acquired = pov_signals(marker_detector, far, blank)
                tracked = pov_signals(marker_detector, near, far)
                lost = pov_signals(marker_detector, blank, near)
                self.assertEqual(acquired["prey_species"], animal)
                self.assertFalse(acquired["same_target"])
                self.assertTrue(tracked["same_target"])
                self.assertLess(tracked["target_range"], acquired["target_range"])
                self.assertEqual(lost, {"prey": False})

    def test_all_species_tracking_pickup_and_interrupt(self):
        with patch.dict(CONFIG, enable_hunt_find=True, enable_hunt_strike=True):
            for species, meat in ANIMAL_MEAT.items():
                with self.subTest(species=species):
                    sight = {"prey": True, "prey_species": species, "same_target": True,
                             "prey_aimed": True, "target_range": 1.5}
                    stages = [{}, dict(sight, target_range=None), dict(sight, target_range=4),
                              sight, {"prey": False}, dict(sight, prey_drop=True),
                              {meat: 1, "meat": 1}]
                    actual = self.drive(stages, species=species)
                    self.assertEqual([d.phase_id for d, _ in actual[:-1]],
                                     ["find", "track", "approach", "strike", "track", "pickup"])
                    self.assertTrue(actual[-1][1].outcome["success"])
                    self.assertNotEqual(actual[-1][0].skill_id, "hunting")
                    self.assertEqual(self.drive([sight, sight], masked_attack=True, species=species)[-1][0].phase_id, "approach")
                    danger = self.drive([sight, dict(sight, air=70)], species=species)
                    self.assertEqual(danger[-1][0].phase_id, "restore_air")
                    timed = self.drive([{}], species=species, memory=self.drive([{}])[0][1], start=320)
                    self.assertTrue(timed[0][1].outcome["failure"])

    def test_unknown_water_and_open_roof_stay_unknown(self):
        result = self.drive([{"air": 100}, {"air": 300}, {"air": 300}])
        self.assertEqual(result[-1][0].phase_id, "leave_water")
        self.assertIsNone(result[-1][1].outcome["success"])
        env, _ = mock_state(dirt=3)
        state = plain_state(env._obs(), snapshot(env._obs()))
        state.update(sky=False, pos=(0.,61.,0.), dirt=2)
        memory = Memory(1, "measured", tick=10864, last=Decision("shelter","seal","shaft_three_deep"))
        memory.shaft = (0.,64.,0.)
        memory.before = dict(state, dirt=3)
        _, end = decide({"episode":1,"clock":"measured","tick":10896,
                         "state":state,"obs":{"mask":action_mask(snapshot(env._obs()))},"last_macro":"seal_above",
                         "placement_consumed":None}, memory)
        self.assertFalse(end.seal_proxy)
        self.assertIsNone(end.outcome["success"])


class LifecycleTests(unittest.TestCase):
    def test_repeat_and_single_place_and_recipe_instruction(self):
        for repeat in (1, 8):
            for macro, inventory, high_key, expected_tick in (
                ("craft_planks", {"log": 5}, "craft", 8),
                ("place_table", {"crafting_table": 1, "planks": 6, "stick": 4}, "place", 16),
                ("seal_above", {"dirt": 1}, "place", 32),
                ("dig_down", {}, None, 64),
            ):
                with self.subTest(repeat=repeat, macro=macro):
                    env = MockSurviveEnv(action_repeat=repeat, privileged=False)
                    raw = env.reset()
                    env.inv.update(inventory)
                    env.x = 0.1
                    raw, agent, view = env._obs(), SkillAgent(), EvaluatorView(env)
                    actions = []
                    with patch.object(agent, "_choose_macro", return_value=(macro, "fixture")):
                        for _ in range(expected_tick // repeat):
                            actions.append(agent(raw, view))
                            raw, _, _, _ = env.step(actions[-1])
                    self.assertEqual(agent.mem.decisions, 1)
                    if high_key:
                        self.assertEqual(sum(act[high_key] != "none" for act in actions), 1)
                    self.assertIsNone(agent(raw, view, terminal=True))
                    self.assertEqual(agent.boundaries[-1]["tick"], expected_tick)
                    self.assertEqual(agent.boundaries[-1]["previous_macro"], macro)
                    self.assertEqual(len(agent.boundaries), 2)

    def test_repeats_give_same_camera_rotation_and_turn_duration(self):
        ends = []
        for repeat in (1, 8):
            env = MockSurviveEnv(action_repeat=repeat, privileged=False)
            raw = env.reset()
            initial_yaw = env.yaw
            view, agent = EvaluatorView(env), SkillAgent()
            with patch.object(agent, "_choose_macro", return_value=("turn_right_big", "fixture")):
                for _ in range(8 // repeat):
                    raw, _, _, _ = env.step(agent(raw, view))
            agent(raw, view, terminal=True)
            ends.append(((env.yaw - initial_yaw + 180) % 360 - 180, agent.boundaries[-1]["tick"]))
        np.testing.assert_allclose(ends, [(60, 8), (60, 8)], atol=1e-6)

    def test_termination_reset_and_clock_sources(self):
        env, _ = mock_state(log=5)
        agent, view = SkillAgent(), EvaluatorView(env)
        raw = env._obs()
        agent(raw, view, tick=0)
        with self.assertRaises(ValueError):
            agent(raw, view)
        agent(raw, view, tick=8, terminal=True)
        self.assertIsNone(agent(raw, view))
        agent.reset()
        self.assertIsInstance(agent(raw, view), dict)
        self.assertEqual(agent.boundaries[0]["clock"], "accumulated")
        self.assertIsInstance(agent(raw, EvaluatorView(env)), dict)
        self.assertEqual(agent.boundaries[0]["tick"], 0)
        one = MockSurviveEnv(action_repeat=1)
        raw = one.reset()
        one_view = EvaluatorView(one)
        agent(raw, one_view)
        self.assertIsNone(agent(raw, one_view, terminal=True))
        self.assertEqual(len(agent.queue), 0)
        self.assertIn("interrupted", agent.boundaries[-1])

    def test_seven_control_phases_never_call_bc(self):
        for pair in CONTROL_ONLY:
            with self.subTest(pair=pair):
                env, _ = mock_state()
                policy = Mock(side_effect=AssertionError("zero-support model invocation"))
                dispatch = Dispatch(frozenset({pair, ("navigation", "search"), ("shelter", "site"),
                                               ("combat", "retreat")}), (), frozenset())
                agent = SkillAgent(policy, dispatch=dispatch)
                decision = Decision(*pair, "test")
                with patch("mc_rl.skill_agent.decide", return_value=(decision, Memory(1, "accumulated"))):
                    agent(env._obs(), EvaluatorView(env))
                self.assertEqual(agent.boundaries[0]["requested"], decision)
                self.assertTrue(agent.boundaries[0]["source"].startswith("controller"))
                policy.assert_not_called()

    def test_private_fields_and_outcome_cannot_influence_model_or_control(self):
        env, _ = mock_state()
        base = env._obs()
        perturbed = deepcopy(base)
        perturbed.update(privileged={"nearby_entities": [{"name":"Rabbit","health":0}]},
                         annotations={"success":True}, next_observation={"meat":999}, seed=12)
        outputs = []
        inputs = []
        def policy(obs, skill, phase):
            inputs.append((obs, skill, phase))
            logits = np.zeros(33)
            logits[MACRO_INDEX["eat"]] = 5
            return logits
        detector = Mock(return_value={"future_outcome": True, "teacher": "ignore"})
        for raw in (base, perturbed):
            a = SkillAgent(policy, dispatch=Dispatch(frozenset({("navigation","search")}), (), frozenset()),
                           detector=detector)
            a(raw, EvaluatorView(env))
            outputs.append(a.boundaries[0]["action"])
        self.assertEqual(outputs, ["noop", "noop"])
        self.assertEqual(len(inputs), 2)
        self.assertEqual(set(inputs[0][0]), {"pov","vec","mask"})
        for key in inputs[0][0]:
            np.testing.assert_array_equal(inputs[0][0][key], inputs[1][0][key])
        self.assertEqual(detector.call_count, 2)
        self.assertIsNone(detector.call_args.args[1])

    def test_blocked_dispatch_is_empty(self):
        dispatch = Dispatch.load()
        self.assertFalse(dispatch.supported)
        self.assertFalse(dispatch.hunt_windows)


if __name__ == "__main__":
    unittest.main()
