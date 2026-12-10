"""New restoration regressions only; fixtures never alter real observations."""
import json,unittest
from types import SimpleNamespace
from collections import defaultdict
from .record import OUT
from .controller_revision11 import SupplementTeacher
from .controller_revision10 import SupplementTeacher as Previous
from mc_rl.tasks import get_task
from mc_rl.features import snapshot
from mc_rl.macros import MACROS,action_mask

class RestorationTests(unittest.TestCase):
 def teacher(self,seed=720115):
  t=SupplementTeacher(seed);t.reset(get_task('survive_day'));return t
 def mem(self,tick=3000,last='noop'):
  return SimpleNamespace(ticks=tick,last_macro=last,spawn=None)
 def tracker(self):return SimpleNamespace(events=defaultdict(int),collected=defaultdict(int,log=5))
 def boundary(self,episode,step):
  return json.loads((OUT/'raw'/episode/'boundaries'/('%06d.json'%step)).read_text(encoding='utf8'))
 def test_full_food_rabbit_pickup_does_not_start_an_underground_cook(self):
  b=self.boundary('016_720123',307);self.assertEqual(b['state']['food'],20)
  t=self.teacher(720119);a=t.act(b['state'],b['diagnostic']['priv'],self.mem(b['ticks']),self.tracker())
  self.assertEqual(t.intent['skill_id'],'navigation');self.assertIsNone(t.cook_started)
  self.assertTrue(action_mask(b['state'])[MACROS.index(a)])
 def test_ready_stone_can_finish_furnace_after_old_2400_tick_cutoff(self):
  folder=OUT/'raw/016_720123/boundaries'
  b=next(json.loads(p.read_text(encoding='utf8')) for p in sorted(folder.glob('*.json')) if json.loads(p.read_text(encoding='utf8'))['state']['cobblestone']>=8)
  # Diagnostic counterfactual hunger only; raw fixture is unchanged on disk.
  s=dict(b['state'],food=19);m=self.mem(b['ticks']);t=self.teacher(720119);t.cook_started=m.ticks-2500
  a=t.act(s,b['diagnostic']['priv'],m,self.tracker())
  self.assertEqual(a,'place_table');self.assertTrue(action_mask(s)[MACROS.index(a)])
  old=Previous(720123);old.reset(get_task('survive_day'));old.cook_started=m.ticks-2500
  self.assertEqual(old.act(s,b['diagnostic']['priv'],m,self.tracker()),'equip_meat')
 def test_auto_selected_cooked_meat_after_running_gets_explicit_chain(self):
  b=self.boundary('010_720109',1132);s=dict(b['state']);t=self.teacher(720114);m=self.mem(b['ticks'],'sprint_jump')
  self.assertEqual(t.act(s,b['diagnostic']['priv'],m,self.tracker()),'equip_sword')
  self.assertTrue(t.intent['setup']);self.assertEqual(t.intent['eligibility'],'diagnostic')
  s['hand']='wooden_sword';m.last_macro='equip_sword'
  self.assertEqual(t.act(s,b['diagnostic']['priv'],m,self.tracker()),'equip_meat')
  s['hand']='cooked_beef';m.last_macro='equip_meat'
  self.assertEqual(t.act(s,b['diagnostic']['priv'],m,self.tracker()),'eat')
  self.assertEqual(t.intent['eligibility'],'candidate');self.assertFalse(t.intent['setup'])
 def test_low_food_and_low_life_bypass_cooking(self):
  for food,life in ((5,20),(14,8)):
   s=snapshot(dict(inventory={'rabbit':1,'wooden_sword':1,'wooden_pickaxe':1},equipped_items={'mainhand':{'type':'rabbit'}},life_stats={'food':food,'life':life}))
   t=self.teacher(720119);t.act(s,{},self.mem(),self.tracker())
   self.assertEqual(t.intent['skill_id'],'food');self.assertIsNone(t.cook_started)
 def test_cooking_has_a_hard_bound(self):
  b=self.boundary('016_720123',307);s=dict(b['state'],food=14);t=self.teacher(720119);t.cook_started=1000
  a=t.act(s,b['diagnostic']['priv'],self.mem(5800),self.tracker())
  self.assertIn(a,('equip_meat','eat'));self.assertEqual(t.intent['skill_id'],'food')
 def test_full_day_hunting_still_requires_hunger(self):
  for food,skill in ((20,'navigation'),(15,'hunting')):
   s=snapshot({});s.update(food=food,wooden_sword=1,ticks=3000)
   t=self.teacher();t.act(s,{},self.mem(),self.tracker());self.assertEqual(t.intent['skill_id'],skill)
 def test_named_hostile_still_preempts(self):
  s=snapshot({});s.update(food=15,wooden_sword=1,ticks=3000)
  t=self.teacher();t.act(s,dict(entities=[dict(name='Zombie',dx=1,dy=0,dz=1)]),self.mem(),self.tracker())
  self.assertEqual(t.intent['skill_id'],'combat');self.assertEqual(t.intent['eligibility'],'teacher_only')
 def test_new_rabbit_slot_does_not_chase_cow_or_modify_raw_priv(self):
  s=snapshot({});s.update(food=15,wooden_sword=1,ticks=3000)
  t=self.teacher(720119);t.mem=self.mem();t.hunt_started=3000;t.search_steps=4
  p=dict(entities=[dict(name='Cow',dx=0,dy=0,dz=1)],ray=None);t.hunt(s,p)
  self.assertEqual(t.intent['phase_id'],'find');self.assertEqual(len(p['entities']),1)

if __name__=='__main__':unittest.main()
