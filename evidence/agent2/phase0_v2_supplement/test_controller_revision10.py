"""Offline tests for frozen-teacher recovery reuse. Never calls a real environment."""
import unittest
from types import SimpleNamespace
from mc_rl.features import snapshot,MEAT_ITEMS
from mc_rl.tasks import get_task
from mc_rl.privileged import ANIMALS
from .controller_revision10 import SupplementTeacher
class Revision10Tests(unittest.TestCase):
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
 def test_recorded_low_air_does_not_repeat_land_chopping(self):
  import json
  from pathlib import Path
  from mc_rl.macros import MACROS,action_mask
  from .controller_revision3 import SupplementTeacher as PreviousTeacher
  folder=Path(__file__).resolve().parents[3]/'runs/demo/phase0_v2_supplement/raw/004_720103/boundaries'
  examples=[]
  for p in sorted(folder.glob('*.json')):
   b=json.loads(p.read_text(encoding='utf8'))
   if b['state']['air']<80 and b['state']['life']>0:examples.append(b)
  self.assertTrue(examples)
  reproduced=False
  for b in examples:
   state=b['state'];priv=b['diagnostic']['priv'];mem=SimpleNamespace(ticks=state['ticks'],last_macro='noop',spawn=None)
   old=PreviousTeacher(720103);old.reset(get_task('survive_day'))
   reproduced |= old.act(state,priv,mem,SimpleNamespace())=='chop'
   t=SupplementTeacher(720103);t.reset(get_task('survive_day'));a=t.act(state,priv,mem,SimpleNamespace())
   self.assertIn(a,('forward_jump','look_level'));self.assertTrue(action_mask(state)[MACROS.index(a)])
   self.assertEqual(t.intent['eligibility'],'teacher_only')
  self.assertTrue(reproduced)
 def test_recorded_chicken_miss_requires_aim_correction(self):
  import json,copy
  from pathlib import Path
  from .controller_revision3 import SupplementTeacher as PreviousTeacher
  b=json.loads((Path(__file__).resolve().parents[3]/'runs/demo/phase0_v2_supplement/raw/005_720104/boundaries/001140.json').read_text())
  s=b['state'];priv=b['diagnostic']['priv'];m=SimpleNamespace(ticks=s['ticks'],last_macro='attack',spawn=None)
  old=PreviousTeacher(720104);old.reset(get_task('survive_day'));old.mem=m;old.hunt_started=s['ticks'];old.search_steps=4
  self.assertEqual(old.hunt(s,priv),'attack')
  t=SupplementTeacher(720104);t.reset(get_task('survive_day'));t.mem=m;t.hunt_started=s['ticks'];t.search_steps=4
  self.assertEqual(t.hunt(s,priv),'look_down');self.assertEqual(t.intent['eligibility'],'teacher_only')
  aligned=dict(s,pitch=30);self.assertIn(t.hunt(aligned,priv),('forward','back'))
  hit=copy.deepcopy(priv);hit['ray']=dict(hit='entity',type='Chicken',distance=1.9)
  self.assertEqual(t.hunt(aligned,hit),'attack')
 def test_small_prey_geometry_has_no_endless_unconfirmed_attack(self):
  for species in ('Chicken','Rabbit'):
   t,s,m=self.make(food=15,dy=0);s.update(pitch=30,yaw=0);t.mem=m;t.hunt_started=m.ticks;t.search_steps=4
   priv=dict(entities=[dict(name=species,dx=0,dy=0,dz=1.9)],ray=None)
   self.assertNotEqual(t.hunt(s,priv),'attack')
 def odd_preparation(self,food=20,tick=1000):
  t=SupplementTeacher(720107);t.reset(get_task('survive_day'));s=snapshot({});s.update(food=food,ticks=tick,wooden_sword=1,planks=7,stick=3,table_near=1)
  return t,s,SimpleNamespace(ticks=tick,last_macro='noop',spawn=None),SimpleNamespace(collected={'log':5},events={'table_placed':1})
 def test_cooking_preparation_makes_pick_at_existing_table(self):
  from mc_rl.macros import MACROS,action_mask
  t,s,m,tr=self.odd_preparation();a=t.act(s,{},m,tr)
  self.assertEqual(a,'craft_pickaxe');self.assertTrue(action_mask(s)[MACROS.index(a)]);self.assertEqual(t.intent['eligibility'],'teacher_only')
 def test_cooking_preparation_keeps_portable_table_and_fuel(self):
  t,s,m,tr=self.odd_preparation();s.update(wooden_pickaxe=1,planks=5,log=1)
  self.assertEqual(t.act(s,{},m,tr),'craft_table')
  s.update(crafting_table=1,planks=1)
  self.assertEqual(t.act(s,{},m,tr),'sprint_jump');self.assertTrue(t.cook_prep_done)
 def test_hunger_and_tick_bound_preempt_extra_preparation(self):
  t,s,m,tr=self.odd_preparation(food=15)
  self.assertEqual(t.act(s,{},m,tr),'look_level');self.assertEqual(t.intent['phase_id'],'find')
  t,s,m,tr=self.odd_preparation(tick=2000)
  self.assertEqual(t.act(s,{},m,tr),'sprint_jump');self.assertEqual(t.intent['skill_id'],'navigation')
 def test_auxiliary_species_preference_preserves_raw_entities(self):
  t=SupplementTeacher(720118);t.reset(get_task('hunt'));s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword',ticks=3000)
  m=SimpleNamespace(ticks=3000,last_macro='noop',spawn=None);t.mem=m;t.hunt_started=3000;t.search_steps=4
  priv=dict(entities=[dict(name='Cow',dx=0,dy=0,dz=1),dict(name='Rabbit',dx=10,dy=0,dz=0)],ray=None)
  self.assertEqual(t.hunt(s,priv),'turn_left_big');self.assertEqual(len(priv['entities']),2);self.assertEqual(t.intent['eligibility'],'teacher_only')

"""Replay the real generic-entity false threat; no real environment startup."""
import copy,json,unittest
from types import SimpleNamespace
from .record import OUT
from .controller_revision6 import SupplementTeacher as Previous
from .controller_revision10 import SupplementTeacher
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS,action_mask

class Revision10Regression(unittest.TestCase):
 def boundary(self):
  return json.loads((OUT/'raw/008_720107/boundaries/000913.json').read_text())
 def teacher(self,cls,b):
  t=cls(720107);t.reset(get_task('survive_day'));t.hunt_started=9608;t.search_steps=4
  m=SimpleNamespace(ticks=b['ticks'],last_macro='turn_left_big',spawn=None)
  return t,m
 def test_real_xporb_is_not_a_confirmed_hostile(self):
  b=self.boundary();self.assertTrue(any(e['name']=='XPOrb' for e in b['diagnostic']['packet']['entities']))
  self.assertFalse(any(e['name'] in ('Zombie','Skeleton','Creeper','Spider') for e in b['diagnostic']['packet']['entities']))
  old,m=self.teacher(Previous,b);old.act(b['state'],b['diagnostic']['priv'],m,SimpleNamespace())
  self.assertEqual(old.intent['skill_id'],'combat')
  t,m=self.teacher(SupplementTeacher,b);a=t.act(b['state'],b['diagnostic']['priv'],m,SimpleNamespace())
  self.assertEqual(t.intent['skill_id'],'hunting');self.assertEqual(t.intent['phase_id'],'pickup')
  self.assertFalse(t.outcomes);self.assertTrue(action_mask(b['state'])[MACROS.index(a)])
  self.assertEqual(t.intent['eligibility'],'teacher_only')
 def test_known_hostiles_still_preempt(self):
  for species,damage in [('Zombie',0),('Skeleton',0),('Creeper',0),('Spider',0)]:
   b=self.boundary();b['state']['damage_recent']=damage
   p=copy.deepcopy(b['diagnostic']['priv']);p['entities']=[dict(name=species,dx=1,dy=0,dz=1)]
   t,m=self.teacher(SupplementTeacher,b);t.act(b['state'],p,m,SimpleNamespace())
   self.assertEqual(t.intent['skill_id'],'combat');self.assertEqual(t.outcomes[0]['event'],'hunt_preempted_threat')

class Revision10Cooking(unittest.TestCase):
 def test_real_prepared_cook_can_finish_furnace_after_1200ticks(self):
  b=json.loads((OUT/'raw/008_720107/boundaries/000983.json').read_text())
  self.assertGreaterEqual(b['state']['cobblestone'],8)
  self.assertGreaterEqual(b['state']['crafting_table'],1)
  self.assertGreater(b['ticks']-9872,1200-16)
  t=SupplementTeacher(720107);t.reset(get_task('survive_day'));t.cook_started=9872
  m=SimpleNamespace(ticks=b['ticks'],last_macro='chop',spawn=None)
  a=t.act(b['state'],b['diagnostic']['priv'],m,SimpleNamespace(events={},collected={'log':5}))
  self.assertEqual(a,'place_table');self.assertTrue(action_mask(b['state'])[MACROS.index(a)])
  b=json.loads((OUT/'raw/008_720107/boundaries/000963.json').read_text())
  m.ticks=9872+2400
  a=t.act(b['state'],b['diagnostic']['priv'],m,SimpleNamespace(events={},collected={'log':5}))
  self.assertIn(a,('equip_meat','eat'));self.assertEqual(t.intent['skill_id'],'food')
class Revision10Species(unittest.TestCase):
 def test_absent_target_does_not_terminate_on_unrelated_animal_or_meat(self):
  t=SupplementTeacher(720118);t.reset(get_task('hunt'));s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword',ticks=3000)
  m=SimpleNamespace(ticks=3000,last_macro='noop',spawn=None);t.mem=m;t.hunt_started=3000;t.search_steps=4
  t.sighting=(0,1,3000)
  p=dict(entities=[dict(name='Cow',dx=0,dy=0,dz=1),dict(name='beef',dx=0,dy=0,dz=1)],ray=None)
  t.hunt(s,p)
  self.assertEqual(t.intent['phase_id'],'find');self.assertIsNone(t.sighting);self.assertEqual(len(p['entities']),2)
 def test_early_survive_day_world_keeps_opportunistic_hunting(self):
  t=SupplementTeacher(720108);t.reset(get_task('survive_day'));s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword',ticks=3000)
  t.mem=SimpleNamespace(ticks=3000,last_macro='noop',spawn=None);t.hunt_started=3000;t.search_steps=4
  t.hunt(s,dict(entities=[dict(name='Cow',dx=0,dy=0,dz=1)],ray=None))
  from .controller_revision8 import SupplementTeacher as Baseline
  old=Baseline(720108);old.reset(get_task('survive_day'));old.mem=t.mem;old.hunt_started=3000;old.search_steps=4
  old.hunt(s,dict(entities=[dict(name='Cow',dx=0,dy=0,dz=1)],ray=None))
  self.assertEqual(t.intent,old.intent);self.assertNotEqual(t.intent['phase_id'],'find')
class Revision10CookedEquip(unittest.TestCase):
 def test_real_auto_selected_cooked_output_gets_explicit_equip_chain(self):
  b=json.loads((OUT/'raw/010_720109/boundaries/001132.json').read_text())
  self.assertEqual(b['state']['hand'],'cooked_beef');self.assertEqual(b['state']['food'],13)
  t=SupplementTeacher(720109);t.reset(get_task('survive_day'))
  m=SimpleNamespace(ticks=b['ticks'],last_macro='smelt_meat',spawn=None)
  a=t.act(b['state'],b['diagnostic']['priv'],m,SimpleNamespace())
  self.assertEqual(a,'equip_sword');self.assertTrue(action_mask(b['state'])[MACROS.index(a)])
  self.assertTrue(t.intent['setup']);self.assertEqual(t.intent['eligibility'],'diagnostic')
  s=dict(b['state'],hand='wooden_sword');m.last_macro='equip_sword'
  self.assertEqual(t.act(s,b['diagnostic']['priv'],m,SimpleNamespace()),'equip_meat')
  self.assertFalse(t.intent['setup']);self.assertEqual(t.intent['eligibility'],'candidate')
  s['hand']='cooked_beef';m.last_macro='equip_meat'
  self.assertEqual(t.act(s,b['diagnostic']['priv'],m,SimpleNamespace()),'eat')
  self.assertFalse(t.intent['setup'])
if __name__=='__main__':unittest.main()
