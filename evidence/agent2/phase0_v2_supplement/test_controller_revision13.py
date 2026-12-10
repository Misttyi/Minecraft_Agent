"""Replay the recorded four-log preparation stall without modifying its source."""
import json,unittest
from . import test_controller_revision12 as prior
from .controller_revision12 import SupplementTeacher as Before
from .controller_revision13 import SupplementTeacher
from .record import H
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS,action_mask

class Revision13Tests(prior.Revision12Tests):
 def teacher(self,seed=720115):
  t=SupplementTeacher(seed);t.reset(get_task('survive_day'));return t
 def test_recorded_four_logs_start_crafting_before_abandoning_preparation(self):
  f=json.loads((H/'restoration/r13_fixture.json').read_text(encoding='utf8'))
  b=self.boundary(f['episode_id'],f['boundary']);s=b['state'];p=b['diagnostic']['priv']
  self.assertEqual(s['log'],4);self.assertEqual(s['food'],20)
  tracker=self.tracker();tracker.collected['log']=4
  old=Before(720117);old.reset(get_task('survive_day'));old.act(s,p,self.mem(b['ticks']),tracker)
  self.assertEqual(old.intent['skill_id'],'navigation')
  t=self.teacher(720117);a=t.act(s,p,self.mem(b['ticks']),tracker)
  self.assertEqual(a,'craft_planks');self.assertTrue(action_mask(s)[MACROS.index(a)])
  self.assertEqual(t.intent['eligibility'],'teacher_only')
  t=self.teacher(720117);t.act(s,p,self.mem(3200),tracker)
  self.assertEqual(t.intent['skill_id'],'navigation')
 def test_four_logs_do_not_extend_preparation_when_materials_are_gone(self):
  s=prior.prior.snapshot({});s.update(food=20,ticks=2500)
  tracker=self.tracker();tracker.collected['log']=4
  t=self.teacher();t.act(s,{},self.mem(2500),tracker)
  self.assertEqual(t.intent['skill_id'],'navigation')

if __name__=='__main__':unittest.main()
