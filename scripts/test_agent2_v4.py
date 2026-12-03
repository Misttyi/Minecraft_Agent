import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.agent2_collect_v4 import HandoffExpert
from scripts.audit_agent2_v4 import animal_events, bench_events


def frame(tick, **updates):
    r = dict(
        ticks=tick,
        macro="forward",
        targets=[],
        ray=None,
        yaw=0,
        pitch=0,
        hand="wooden_sword",
        meat=0,
        food=20,
        crafting_table=0,
        table_near=False,
        table_pos=None,
        log=0,
        planks=0,
        stick=0,
        wooden_sword=0,
        wooden_pickaxe=0,
    )
    r.update(updates)
    return r


class StageTests(unittest.TestCase):
    def test_swings_and_other_animals_do_not_prove_hit(self):
        pig = dict(id="p", name="Pig", dx=0, dy=0.7, dz=2, life=10)
        seen = frame(0, targets=[pig], ray="entity:Pig@1.7")
        after = frame(16, macro="attack", targets=[dict(pig, id="other", life=6)])
        self.assertIsNone(animal_events([seen, after])["hit"])
        after["targets"] = [dict(pig, life=6)]
        self.assertEqual(animal_events([seen, after])["hit"], 1)

    def test_same_animal_absent_then_returned(self):
        pig = dict(id="p", name="Pig", dx=4, dy=0, dz=5, life=10)
        rows = [
            frame(0, targets=[pig]),
            frame(8),
            frame(24, missing_id="p", search_phase="return_to_sighting"),
            frame(48, targets=[pig]),
        ]
        self.assertEqual(animal_events(rows)["reacquired"][0]["return_index"], 2)
        rows[2]["meat"] = 1
        self.assertEqual(animal_events(rows)["reacquired"], [])
        rows[2]["meat"] = 0
        rows[-1]["targets"] = [dict(pig, id="new")]
        self.assertEqual(animal_events(rows)["reacquired"], [])

    def test_meal_requires_both_changes(self):
        r = frame(8, hand="beef", meat=2, food=19)
        s = frame(48, macro="eat", hand="beef", meat=2, food=20)
        self.assertIsNone(animal_events([r, s])["meal"])
        s["meat"] = 1
        self.assertEqual(animal_events([r, s])["meal"], 1)

    def test_bench_return_requires_existing_original_table(self):
        pos = [1, 64, 2]
        t = [
            frame(0, crafting_table=1),
            frame(16, macro="place_table", table_near=True, table_pos=pos),
            frame(48, table_pos=pos),
            frame(96, macro="chop", table_pos=pos, log=1),
            frame(144, macro="craft_stick", stick=4, table_pos=pos),
            frame(168, table_near=True, table_pos=pos),
            frame(184, macro="craft_sword", wooden_sword=1, table_pos=pos, table_near=True),
        ]
        self.assertEqual(bench_events(t)["tool"], 6)
        other = deepcopy(t)
        other[5]["table_pos"] = [9, 63, 9]
        self.assertIsNone(bench_events(other)["tool"])
        other = deepcopy(t)
        other[4], other[5] = other[5], other[4]
        other[4]["stick"] = 0
        other[5]["table_near"] = True
        self.assertIsNone(bench_events(other)["tool"])


class TeacherTests(unittest.TestCase):
    def test_placed_table_changes_resource_goal(self):
        teacher = HandoffExpert(2600)
        teacher.bench_attempts = 0
        teacher.chop_toward = Mock(return_value="chop")
        teacher.walk_bearing = Mock(return_value="forward")
        state = frame(24, table_near=True, table_offset=(2, 0, 0))
        tracker = SimpleNamespace(events={"table_placed": 1})
        memory = SimpleNamespace(table_pos=(0, 64, 0))

        def action(**changes):
            state.update(changes)
            return teacher.tools(state, {"logs": []}, memory, tracker)

        self.assertEqual(action(), "chop")
        self.assertEqual(action(log=1, table_near=False), "craft_planks")
        self.assertEqual(action(log=0, planks=8), "craft_stick")
        self.assertEqual(action(planks=6, stick=4), "forward")
        self.assertEqual(action(table_near=True), "craft_sword")
        self.assertEqual(action(wooden_sword=1, planks=4, stick=3), "craft_pickaxe")

    def test_no_visible_prey_returns_to_last_known_location(self):
        teacher = HandoffExpert(2702)
        teacher.last_seen = {"cow-id": (9, 64, -6, 24, 10)}
        teacher.walk_bearing = Mock(return_value="forward")
        action = teacher.hunt(frame(64, x=0, y=64, z=0), {"entities": []})
        self.assertEqual(
            (action, teacher.missing_id, teacher.search_phase),
            ("forward", "cow-id", "return_to_sighting"),
        )


if __name__ == "__main__":
    unittest.main()
