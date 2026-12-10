"""Offline fixtures for bounded resource preparation; not collected evidence."""
import unittest
from types import SimpleNamespace
from mc_rl.features import snapshot
from mc_rl.tasks import get_task
from .controller_revision2 import SupplementTeacher
class RevisionTests(unittest.TestCase):
 def test_empty_unarmed_food15_starts_public_find(self):
  t=SupplementTeacher(720102);t.reset(get_task('survive_day'));s=snapshot({});s['food']=15
  a=t.act(s,{},SimpleNamespace(ticks=2000),SimpleNamespace())
  self.assertEqual(a,'look_level');self.assertEqual(t.intent['phase_id'],'find');self.assertEqual(t.outcomes[0]['meat'],0)
 def test_resource_search_does_not_block_natural_consumption(self):
  t=SupplementTeacher(720102);t.reset(get_task('survive_day'));s=snapshot({})
  self.assertEqual(t.act(s,{},SimpleNamespace(ticks=1600),SimpleNamespace()),'sprint_jump')
 def test_air_recovery_still_preempts_hunger(self):
  t=SupplementTeacher(720102);t.reset(get_task('survive_day'));s=snapshot({});s.update(food=5,air=250)
  t.act(s,{},SimpleNamespace(ticks=2000,spawn=None),SimpleNamespace())
  self.assertEqual(t.intent['phase_id'],'restore_air')
if __name__=='__main__':unittest.main()
