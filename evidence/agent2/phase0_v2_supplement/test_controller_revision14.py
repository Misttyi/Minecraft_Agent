"""Recorded placement deadlock and geometry guard regressions."""
import unittest
from . import test_controller_revision13 as prior
from .controller_revision13 import SupplementTeacher as Before
from .controller_revision14 import SupplementTeacher
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS,action_mask
from mc_rl.privileged import grid_index

class Revision14Tests(prior.Revision13Tests):
 def teacher(self,seed=720115):
  t=SupplementTeacher(seed);t.reset(get_task('survive_day'));return t
 def test_ready_stone_can_finish_furnace_after_old_2400_tick_cutoff(self):
  # R14 now clears this same recorded shaft instead of repeating a failed placement.
  import json
  from .record import OUT
  b=next(json.loads(p.read_text(encoding='utf8')) for p in sorted((OUT/'raw/016_720123/boundaries').glob('*.json')) if json.loads(p.read_text(encoding='utf8'))['state']['cobblestone']>=8)
  s=dict(b['state'],food=19);t=self.teacher(720119);t.cook_started=b['ticks']-2500
  a=t.act(s,b['diagnostic']['priv'],self.mem(b['ticks']),self.tracker())
  self.assertEqual(a,'look_up');self.assertEqual(t.intent['skill_id'],'crafting')
  self.assertTrue(action_mask(s)[MACROS.index(a)])
 def test_recorded_shaft_clears_adjacent_wall_before_retrying_placement(self):
  b=self.boundary('020_720117',1096);s=b['state'];p=b['diagnostic']['priv']
  old=Before(720117);old.reset(get_task('survive_day'));old.mem=self.mem(b['ticks'])
  self.assertEqual(old.cook(s,p,self.tracker()),'place_table')
  t=self.teacher(720117);t.mem=self.mem(b['ticks']);a=t.cook(s,p,self.tracker())
  self.assertEqual(a,'chop');self.assertTrue(action_mask(s)[MACROS.index(a)])
 def test_open_space_does_not_trigger_clearance_and_floor_is_not_mined(self):
  b=self.boundary('020_720117',1096);s=dict(b['state'],x=0.5,y=60,z=0.5,yaw=0,pitch=50)
  grid=[1]*(9*21*21)
  for x in range(-10,11):
   for z in range(-10,11):grid[grid_index(x,-1,z)]=3
  t=self.teacher();t.mem=self.mem();self.assertEqual(t.cook(s,dict(grid=grid),self.tracker()),'place_table')
  self.assertEqual(t.cook(s,{},self.tracker()),'place_table')

if __name__=='__main__':unittest.main()
