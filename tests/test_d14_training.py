"""CPU-only training-boundary regressions. No environment or optimizer."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from presentation import d14_run as run
from mc_rl.features import EpisodeMemory
from mc_rl.tasks import TaskTracker, get_task


def public(life=20, alive=True, y=64, sky=True, food=17):
    return dict(life_stats=dict(life=np.array([life]), is_alive=alive, food=food),
                location_stats=dict(ypos=y, can_see_sky=sky))


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        quiet = patch.object(run, 'announce')
        quiet.start()
        self.addCleanup(quiet.stop)
        r = self.r = run.Run.__new__(run.Run)
        r.path = Path(tmp.name)
        r.task = get_task('survive_day')
        r.tracker = TaskTracker(r.task)
        r.dusk = TaskTracker(get_task('shelter'))
        r.model = SimpleNamespace(buf=[])
        r.budget = SimpleNamespace(d=0, steps=100, e=1, worlds=1, allowed=lambda: True)
        r.public = r.raw = public()
        r.alive = True
        r.history = []
        r.stop = r.timeout = r.smoke = False
        r.live = r.ret = r.approach = r.tick = 0
        r.train_horizon = r.task.horizon
        r.stage = 1
        r.pending = None
        self.agent = SimpleNamespace(mem=EpisodeMemory())
        r.boundary(self.agent)

    def step(self, tick, action, obs, terminal=False):
        r = self.r
        r.budget.d += 1
        r.pending = dict(tick=r.tick, action=action, wood_label=False)
        r.tick = self.agent.mem.ticks = tick
        r.public = r.raw = obs
        r.boundary(self.agent, terminal=terminal)

    def test_zero_hp_overrides_stale_alive_and_truncation(self):
        self.step(6000, 'noop', public())
        self.step(12000, 'noop', public())
        self.step(18000, 'noop', public())
        self.step(21441, 'noop', public(life=2))
        self.r.timeout = True
        with self.assertRaises(run.StopWorld):
            self.step(21447, 'forward', public(life=0))
        r = self.r
        self.assertFalse(r.timeout)
        self.assertTrue(r.model.buf[-1]['done'])
        self.assertEqual(r.model.buf[-1]['reward'], -42)
        self.assertEqual(r.tracker.reward_parts['death'], -40)
        self.assertNotIn('fed', r.tracker.done)
        self.assertNotIn('well_fed', r.tracker.achieved)
        self.assertEqual(r.tracker.score, 45)
        rows = run.rows(r.path/'transitions.jsonl')
        self.assertEqual([x['death_penalty'] for x in rows], [0,0,0,0,-40])

    def test_early_death_at_survival_threshold(self):
        with self.assertRaises(run.StopWorld):
            self.step(23800, 'sneak', public(life=0,food=20), terminal=True)
        self.assertFalse(self.r.tracker.success)
        self.assertNotIn('well_fed', self.r.tracker.achieved)

    def test_environment_death_with_remaining_health(self):
        self.r.alive = False
        with self.assertRaises(run.StopWorld):
            self.step(30, 'forward', public())
        self.assertEqual(self.r.tracker.reward_parts['death'], -40)

    def test_observation_death_and_missing_values(self):
        self.assertFalse(run.training_alive(public(alive=False)))
        self.assertFalse(run.training_alive(public(life=-1)))
        self.assertTrue(run.training_alive(public(life=.5)))
        self.assertTrue(run.training_alive({}))

    def test_alive_game_end_no_death(self):
        with self.assertRaises(run.StopWorld):
            self.step(23999,'sneak',public(life=1),terminal=True)
        self.assertTrue(self.r.tracker.success)
        self.assertEqual(self.r.tracker.reward_parts['death'],0)

    def test_dead_cutoff_does_not_reward_survival(self):
        score=run.cutoff_summary(self.r.tracker,dict(action='noop',tick=0),
                                 public(life=0),23800)
        self.assertFalse(score['success'])
        self.assertEqual(score['score'],0)
        self.assertFalse(self.r.tracker.done)

    def seal(self, tick):
        self.step(tick-80,'noop',public())
        self.step(tick-32,'dig_down',public(y=61))
        self.agent.mem.sealed=1
        self.step(tick,'seal_above',public(y=61,sky=False))
        self.step(tick+400,'sneak',public(y=61,sky=False))

    def test_seal_before_old_window(self):
        self.seal(4752)
        self.assertEqual(self.r.dusk.done['sealed'],4752)
        self.assertEqual(self.r.dusk.score,100)
        self.assertEqual(self.r.tracker.done['shelter'],4752)
        self.assertEqual(self.r.tracker.score,10)
        self.assertAlmostEqual(self.r.ret,sum(self.r.tracker.reward_parts.values()))

    def test_seal_after_old_window_still_on_time(self):
        self.seal(12600)
        self.assertEqual(self.r.tracker.done['shelter'],12600)
        self.assertTrue(self.r.dusk.success)

    def test_late_seal_only_in_diagnostic(self):
        self.seal(13000)
        self.assertTrue(self.r.dusk.success)
        self.assertNotIn('shelter',self.r.tracker.done)

    def test_mining_and_waiting_are_not_sealing(self):
        self.step(4000,'dig_down',public(y=52,sky=False))
        self.step(5000,'sneak',public(y=52,sky=False))
        self.assertFalse(self.r.dusk.success)
        self.assertNotIn('shelter',self.r.tracker.done)


class ControllerTraceTests(unittest.TestCase):
    def test_deep_quarry_exhausts_recovery_before_dusk(self):
        agent = run.load_agent('survive_day')
        agent.reset()
        agent.shaft_start = 64
        agent.chase_end = 4000
        agent.hut.digging({'pos': (0,64,0)})
        state = dict(pos=(0,52,0),y=52,x=0,z=0,life=20,food=20,meat=0,
                     wooden_sword=1,wooden_pickaxe=1,sky=False,pitch=0,torch=0)
        obs = dict(mask=np.zeros(33,dtype=bool))
        routes = []
        for i in range(10):
            agent.mem.ticks=4500+8*i
            routes.append(agent.schedule(state,obs,{})[1])
        self.assertEqual(routes,['recovery/reorient']*8+['survival/hold_night']*2)
        self.assertTrue(agent.hut.finished)
        self.assertIsNone(agent.hut.sealed_at)
