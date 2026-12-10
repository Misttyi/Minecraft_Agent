"""Offline V2 fixtures and exact old-Manager boundary probes; no MineRL reset."""
import json,math,os,sys
from dataclasses import asdict
from unittest.mock import patch
from .record import H,put,check_registration
from mc_rl.features import MEAT_ITEMS,APPENDED_MEAT_ITEMS,snapshot,vectorize
from mc_rl.macros import MACROS,action_mask,expand
from mc_rl.privileged import ANIMALS,MEAT_DROPS
from mc_rl.tasks import TASKS,TASK_INDEX

def main():
 os.environ['PHASE0_BASELINE_ROOT']=str(H/'manager_source')
 sys.path.insert(0,str(H/'manager_source'))
 from test_rules import context_for
 from reference import decide,MEAT
 species=dict(zip(ANIMALS,MEAT_DROPS))
 assert species==dict(Cow='beef',Pig='porkchop',Sheep='mutton',Chicken='chicken',Rabbit='rabbit')
 fixtures=[]
 for item in MEAT_ITEMS:
  raw=dict(inventory={item:2},equipped_items={'mainhand':{'type':'air'}},life_stats={'food':15,'life':20,'air':300})
  s=snapshot(raw)
  assert s[item]==2 and s['meat']==2 and action_mask(s)[MACROS.index('equip_meat')]
  assert expand('equip_meat',s,8)[0]['equip']==item
  raw['equipped_items']['mainhand']['type']=item
  s=snapshot(raw)
  assert s['hand']==item and action_mask(s)[MACROS.index('eat')]
  vec=vectorize(s,TASK_INDEX['survive_day'],len(TASKS))
  for i,key in enumerate(APPENDED_MEAT_ITEMS):
   assert abs(float(vec[61+i])-math.log1p(s[key])/3)<1e-6
  raw['life_stats']['food']=20
  assert not action_mask(snapshot(raw))[MACROS.index('eat')]
  fixtures.append(dict(item=item,equip=True,eat_food15=True,eat_food20=False,kind='synthetic_not_real_evidence'))
 probes=[]
 for tick in (8999,9000):
  c=context_for({'name':'v2_boundary'},dict(tick=tick,state={'food':15,'meat':0,'prey':False}))
  decision,memory=decide(c,None)
  probes.append(dict(tick=tick,food=15,meat=0,decision=asdict(decision)))
 assert probes[0]['decision']['skill_id']=='hunting'
 assert probes[1]['decision']['skill_id']!='hunting'
 c=context_for({'name':'v2_rabbit'},dict(tick=100,state={'food':15,'meat':1,'beef':0,'rabbit':1}))
 # V1 context helper substitutes beef. Remove it and supply the actual V2 mask.
 c['state']['beef']=0
 c['obs']['mask']=action_mask(dict(snapshot({}),**c['state']))
 d,m=decide(c,None)
 assert d.skill_id=='food' and d.phase_id=='equip'
 c['tick']=108;c['state']['hand']='rabbit';c['last_macro']='equip_meat'
 c['obs']['mask']=action_mask(dict(snapshot({}),**c['state']))
 d,m=decide(c,m)
 assert m.outcome['progress'] is False
 gate=''
 with patch('evidence.agent2.phase0_v2_supplement.record.make_base_factory') as factory:
  try:check_registration()
  except RuntimeError as e:gate=str(e)
  else:raise AssertionError('real gate accepted missing registration')
  factory.assert_not_called()
 assert 'not registered' in gate
 result=dict(kind='offline_only',meat_fixtures=fixtures,species=species,manager_boundary_probes=probes,manager_meat_items=sorted(MEAT),rabbit_equip_progress=m.outcome['progress'],real_gate=gate,real_factory_calls=0)
 put(H/'prep_checks_results.json',result)
 print(json.dumps(result))
if __name__=='__main__':main()
