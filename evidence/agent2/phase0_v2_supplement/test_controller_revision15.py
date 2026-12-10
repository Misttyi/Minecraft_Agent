"""Recorded stationary turn loop must advance the existing escape cadence."""
import unittest
from . import test_controller_revision14 as prior
from .controller_revision14 import SupplementTeacher as Before
from .controller_revision15 import SupplementTeacher
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS,action_mask

class Revision15Tests(prior.Revision14Tests):
 def teacher(self,seed=720115):
  t=SupplementTeacher(seed);t.reset(get_task('survive_day'));return t
 def test_recorded_fixed_stuck_counter_does_not_turn_forever(self):
  b=self.boundary('021_720119',585);s=b['state'];p=b['diagnostic']['priv']
  old=Before(720119);old.reset(get_task('survive_day'))
  self.assertTrue(all(old._go(s,p) in ('turn_left_big','turn_right_big') for _ in range(8)))
  t=self.teacher(720119);seq=[t._go(s,p) for _ in range(8)]
  self.assertIn('forward_jump',seq);self.assertLess(sum(x.startswith('turn_') for x in seq),4)
  self.assertTrue(all(action_mask(s)[MACROS.index(a)] for a in seq))
 def test_normal_movement_resets_local_escape_counter(self):
  b=self.boundary('021_720119',585);s=dict(b['state'],stuck=0)
  t=self.teacher();t.escape_calls=9
  self.assertEqual(t._go(s,{}),'forward');self.assertEqual(t.escape_calls,0)

if __name__=='__main__':unittest.main()
