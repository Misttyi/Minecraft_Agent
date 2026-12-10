"""Offline tests for frozen-teacher recovery reuse. Never calls a real environment."""
import unittest
from types import SimpleNamespace
from mc_rl.features import snapshot,MEAT_ITEMS
from mc_rl.tasks import get_task
from mc_rl.privileged import ANIMALS
from .controller_revision3 import SupplementTeacher
class Revision3Tests(unittest.TestCase):
 def make(self,food=20,dy=-12,tick=2000):
  t=SupplementTeacher(720102);t.reset(get_task('survive_day'));s=snapshot({});s.update(food=food,dy=dy,ticks=tick)
  return t,s,SimpleNamespace(ticks=tick,last_macro='noop',spawn=None)
 def test_low_relative_altitude_does_not_force_home(self):
  t,s,m=self.make();self.assertEqual(t.act(s,{},m,SimpleNamespace()),'sprint_jump')
 def test_unarmed_hunger_starts_scan(self):
  t,s,m=self.make(food=15);t.act(s,{},m,SimpleNamespace());self.assertEqual(t.intent['phase_id'],'find')
 def test_all_species_use_updated_hidden_target_set(self):
  for species in ANIMALS:
   t,s,m=self.make(food=15,dy=0);t.hunt_started=2000;t.search_steps=4
   t.act(s,{'entities':[dict(name=species,dx=10,dy=0,dz=2)]},m,SimpleNamespace())
   self.assertEqual(t.intent['eligibility'],'teacher_only');self.assertEqual(t.intent['phase_id'],'track')
 def test_all_ten_meats_use_existing_standard_inventory(self):
  for meat in MEAT_ITEMS:
   t,s,m=self.make(food=15,dy=0);s=snapshot(dict(inventory={meat:2},equipped_items={'mainhand':{'type':meat}},life_stats={'food':15}))
   self.assertEqual(t.act(s,{},m,SimpleNamespace()),'eat')
 def test_shore_recovery_keeps_privileged_basis_out_of_candidates(self):
  t,s,m=self.make(food=5);s['air']=250
  t.act(s,{},m,SimpleNamespace());self.assertEqual(t.intent['phase_id'],'restore_air');self.assertEqual(t.intent['eligibility'],'teacher_only')
if __name__=='__main__':unittest.main()
