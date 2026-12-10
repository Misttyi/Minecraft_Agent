"""Executable, independently specified boundary sequences for the offline rules."""

import ast
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from reference import CONFIG, PHASES, RECIPES, Decision, decide


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PHASE0_BASELINE_ROOT", HERE.parents[2]))
CASES = [json.loads(line) for line in HERE.joinpath("cases.jsonl").read_text(encoding="utf-8").splitlines()]


def project_mask():
    """Run the existing pure mask logic with a Python list standing in for np.ones."""
    tree = ast.parse(ROOT.joinpath("mc_rl/macros.py").read_text(encoding="utf-8"))
    table = next(node for node in tree.body if isinstance(node, ast.Assign)
                 and node.targets[0].id == "MACRO_TABLE")
    indices = {name: index for index, (name, _) in enumerate(ast.literal_eval(table.value))}
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "action_mask")
    scope = {
        "np": SimpleNamespace(ones=lambda size, dtype: [dtype(1)] * size),
        "NUM_MACROS": len(indices), "MACRO_INDEX": indices,
        "MEAT_ITEMS": ("beef", "porkchop", "cooked_beef", "cooked_porkchop"),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "mc_rl/macros.py", "exec"), scope)
    return indices, scope["action_mask"]


MACRO_INDEX, source_mask = project_mask()
BASE_STATE = dict(
    alive=True, life=20, food=20, air=300, pitch=0, pos=[0, 64, 0], sky=True, sun=1, light=15,
    hand="air", meat=0, log=0, planks=0, stick=0, crafting_table=0, wooden_pickaxe=0,
    wooden_sword=0, torch=0, coal=0, dirt=0, cobblestone=0, furnace=0,
    beef=0, porkchop=0, cooked_beef=0, cooked_porkchop=0, table_near=False,
)


def context_for(case, step):
    state = dict(BASE_STATE, **step.get("state", {}))
    if state["meat"] and not state["beef"]:
        state["beef"] = state["meat"]
    mask = source_mask(state)
    for name in step.get("mask_off", []):
        mask[MACRO_INDEX[name]] = False
    return {
        "episode": step.get("episode", case["name"]),
        "clock": step.get("clock", "measured"),
        "tick": step["tick"],
        "task": case.get("task", "survive_day"),
        "obs": {"mask": mask},  # POV and vec are carried through in Phase 1 and unused by rules.
        "state": state,
        "last_macro": step.get("last_macro"),
    }


class RuleTests(unittest.TestCase):
    def test_shared_contract_and_macro_indices(self):
        contract = ROOT.joinpath("docs/agent-task-plans/phase-0/contract.md").read_text(encoding="utf-8")
        phases = {}
        for line in contract.splitlines():
            match = re.match(r"^\| `(\w+)` \| ([^|]+) \|", line)
            if match and match[1] in PHASES:
                phases[match[1]] = tuple(re.findall(r"`(\w+)`", match[2]))
        self.assertEqual(PHASES, phases)
        self.assertEqual(len(MACRO_INDEX), 33)
        self.assertEqual(RECIPES, {key: MACRO_INDEX[key] for key in RECIPES})
        self.assertEqual(CONFIG["schema_version"], "phase0.v1")

    def test_each_contract_phase_has_a_scenario(self):
        self.assertEqual(
            {(skill, phase) for skill, phases in PHASES.items() for phase in phases},
            {tuple(step["expect"][:2]) for case in CASES for step in case["steps"]},
        )
        self.assertEqual(len(CASES), len({case["name"] for case in CASES}))

    def test_rejects_illegal_pair_duplicate_time_and_clock_switch(self):
        with self.assertRaises(ValueError):
            Decision("food", "engage", "invalid")
        context = context_for(CASES[0], CASES[0]["steps"][0])
        _, memory = decide(context, None)
        with self.assertRaises(ValueError):
            decide(context, memory)
        with self.assertRaises(ValueError):
            decide(dict(context, tick=8, clock="accumulated"), memory)
        with self.assertRaises(ValueError):
            decide(dict(context, obs={"mask": [False] * 33}), None)


def scenario_test(case):
    def test(self):
        memory = None
        with patch.dict(CONFIG, {"enable_visual_engagement": case.get("visual", False)}):
            for index, step in enumerate(case["steps"]):
                with self.subTest(index=index, tick=step["tick"]):
                    ctx = context_for(case, step)
                    before = deepcopy((ctx, memory))
                    decision, next_memory = decide(ctx, memory)
                    self.assertEqual((ctx, memory), before)
                    self.assertEqual((decision, next_memory), decide(ctx, memory))
                    memory = next_memory
                    self.assertEqual(list(asdict(decision).values()), step["expect"])
                    for path, expected in step.get("check", {}).items():
                        actual = asdict(memory)
                        for key in path.split("."):
                            actual = actual[key]
                        self.assertEqual(actual, expected, path)
                    self.assertFalse(memory.outcome.get("success") and memory.outcome.get("failure"))
    return test


for scenario in CASES:
    setattr(RuleTests, "test_scenario_" + scenario["name"], scenario_test(scenario))
