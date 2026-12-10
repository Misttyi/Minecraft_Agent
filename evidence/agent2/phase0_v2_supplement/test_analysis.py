"""Synthetic event rejection fixtures, separate from real coverage."""
import copy,unittest
from .analyze import factual_events,hunt_attempts,candidate_runs,tick_exposure
from mc_rl.features import snapshot

def boundary(food=15,hand='rabbit',rabbit=2,tick=0):
 s=snapshot(dict(life_stats={'food':food},equipped_items={'mainhand':{'type':hand}},inventory={'rabbit':rabbit}))
 return dict(state=s,ticks=tick,diagnostic={'priv':{},'packet':{}})
class EventTests(unittest.TestCase):
 def test_macro_crossing_time_bin_is_split_at_exact_boundary(self):
  self.assertEqual(tick_exposure(8992,9008),{'before9000':8,'9000_to_dusk':8,'dusk':0,'night':0})
  self.assertEqual(sum(tick_exposure(10792,13008).values()),2216)
  self.assertEqual(tick_exposure(12992,13008)['night'],8)
  self.assertEqual(tick_exposure(11992,12008)['dusk'],8)
 def test_meal_requires_matching_species_hand_and_food_gain(self):
  a=boundary();b=boundary(food=18,rabbit=1,tick=40)
  m=dict(trace=[a,b],actions=[dict(macro='eat')])
  self.assertEqual(sum(e['event']=='actual_meal' for e in factual_events(m)),1)
  for key,value in [('food',15),('rabbit',2)]:
   bad=copy.deepcopy(m);bad['trace'][1]['state'][key]=value
   self.assertFalse(any(e['event']=='actual_meal' for e in factual_events(bad)))
  bad=copy.deepcopy(m);bad['trace'][0]['state']['hand']='air'
  self.assertFalse(any(e['event']=='actual_meal' for e in factual_events(bad)))
 def test_swing_and_disappearance_are_not_a_confirmed_hit(self):
  a=boundary();a['diagnostic']['priv']['ray']=dict(hit='entity',type='Rabbit',distance=2)
  m=dict(trace=[a,boundary(tick=8)],actions=[dict(macro='attack')])
  self.assertTrue(any(e['event']=='contact_attempt' for e in factual_events(m)))
  self.assertFalse(any(e['event']=='confirmed_hit' for e in factual_events(m)))
 def test_smelting_does_not_become_pickup(self):
  a=boundary(rabbit=0);b=boundary(rabbit=1,tick=16)
  self.assertFalse(any(e['event']=='pickup' for e in factual_events(dict(trace=[a,b],actions=[dict(macro='smelt_meat')]))))
 def test_independent_pickup_label_is_not_inventory_success(self):
  a=boundary(rabbit=0);b=boundary(rabbit=0,tick=8)
  a['diagnostic']['priv']['entities']=[dict(name='rabbit',dx=1,dy=0,dz=1)]
  m=dict(trace=[a,b],actions=[dict(macro='turn_left',skill_id='hunting',phase_id='pickup')])
  events=factual_events(m)
  self.assertEqual(sum(e['event']=='independent_pickup_label' for e in events),1)
  self.assertFalse(any(e['event']=='pickup' for e in events))
  a['diagnostic']['priv']['entities'][0]['name']='item'
  self.assertFalse(any(e['event']=='independent_pickup_label' for e in factual_events(m)))
 def test_candidate_runs_exclude_teacher_uncertain_and_setup(self):
  actions=[dict(eligibility=e,setup=False) for e in ('candidate','candidate','teacher_only','uncertain','candidate')]
  actions.append(dict(eligibility='candidate',setup=True))
  self.assertEqual(candidate_runs(actions),[[0,2],[4,5]])
 def test_hunt_full_fact_chain_is_not_student_admission(self):
  acts=[dict(skill_id='hunting',phase_id=p,eligibility='teacher_only',tick_before=i*8,
             controller_events=[dict(event='hunt_start')] if i==0 else []) for i,p in enumerate(('find','track','approach','strike','pickup'))]
  tr=[boundary(food=15,hand='air',rabbit=0,tick=i*8) for i in range(6)]
  facts=[dict(event='confirmed_hit',species='Rabbit',step=3),dict(event='pickup',species='Rabbit',step=4)]
  m=dict(actions=acts,trace=tr,task='survive_day',recording_stop='macro_limit')
  h=hunt_attempts(m,facts)[0];self.assertTrue(h['complete_fact_chain']);self.assertTrue(h['low_food_survive_day']);self.assertFalse(h['student_whole_chain_eligible'])
  m['trace'][0]['state']['food']=16
  self.assertFalse(hunt_attempts(m,facts)[0]['low_food_survive_day'])
if __name__=='__main__':unittest.main()
