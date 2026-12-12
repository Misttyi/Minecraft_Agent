import unittest,json
from pathlib import Path
import numpy as np
from mc_rl.features import snapshot
from mc_rl.privileged import grid_index
from mc_rl.macros import action_mask,MACRO_INDEX
from .expert import pickup,retreat,entity_roi,pickup_failure,retreat_failure,pickup_route
from evidence.agent2.phase2_expert_followup.corrections import forward_path
class Tests(unittest.TestCase):
    def setUp(self):
        self.s=snapshot({});self.s.update(x=.5,y=64,z=.5,yaw=0,pitch=0)
        self.grid=np.ones(3969,int)
        for x in range(-10,11):
            for z in range(-10,11):self.grid[grid_index(x,-1,z)]=4
        a=np.indices((64,64)).sum(0)%2;self.pov=np.repeat((a*100+60).astype(np.uint8)[:,:,None],3,axis=2);self.mask=action_mask(self.s)
    def priv(self,e):return dict(grid=self.grid,entities=[e],ray=None)
    def test_pickup_requires_item_and_pixels(self):
        e=dict(name='log',dx=0,dy=0,dz=2);p=self.priv(e)
        q=pickup(self.s,p,self.pov,self.mask,'goal:gathering');self.assertIsNotNone(q['action'])
        self.assertIsNone(pickup(self.s,p,np.zeros_like(self.pov),self.mask,'goal:gathering')['action'])
        e['name']='item';self.assertIsNone(pickup(self.s,p,self.pov,self.mask,'goal:gathering')['action'])
    def test_occluded_or_behind_enemy_rejected(self):
        e=dict(name='Skeleton',dx=0,dy=0,dz=-2)
        self.assertIsNone(retreat(self.s,self.priv(e),self.pov,self.mask)['action'])
        e['dz']=3;self.grid[grid_index(0,1,1)]=4
        self.assertIsNone(entity_roi(self.s,self.priv(e),self.pov,e))
    def test_visible_enemy_safe_side_turn_and_mask(self):
        p=self.priv(dict(name='Skeleton',dx=2,dy=0,dz=2))
        q=retreat(self.s,p,self.pov,self.mask);self.assertEqual(q['action'],'turn_right_big')
        self.mask[MACRO_INDEX[q['action']]]=False;self.assertIsNone(retreat(self.s,p,self.pov,self.mask)['action'])
    def test_disagreement_not_enough(self):
        q=dict(action='forward',target=[0,.2,2],roi=dict(box=[1,1,4,4]))
        self.assertIsNone(pickup_failure('look_up',q,self.s,dict(ray=None),[]))
        self.assertIsNone(retreat_failure('back',q,self.s,[]))
        self.assertIsNotNone(retreat_failure('back',q,self.s,[dict(action='back',displacement=0,life_delta=-1)]))
    def test_grass_hit_not_air_chop(self):
        q=dict(action='forward',target=[0,.2,2])
        self.assertIsNone(pickup_failure('chop',q,self.s,dict(ray=dict(hit='block',type='air')),[]))
        self.assertIsNotNone(pickup_failure('chop',q,self.s,dict(ray=None),[]))
    def test_student_failure_contract_excludes_wrong_condition(self):
        p=self.priv(dict(name='log',dx=0,dy=0,dz=2))
        self.assertIsNone(pickup(self.s,p,self.pov,self.mask,'goal:shelter')['action'])
    def test_real_blocked_direct_route_uses_clear_side_corridor(self):
        f=Path(__file__).resolve().parent/'real/02_pickup_91032003/terminal_query.json'
        q=json.loads(f.read_text());self.assertIsNone(forward_path(q['state'],q['priv']))
        route=pickup_route(q['state'],q['priv'],q['query']['target']);self.assertEqual(route['action'],'forward');self.assertEqual(route['offset'],-30)
        self.assertEqual(route['heading'],-120)
        self.assertEqual(forward_path(dict(q['state'],yaw=route['heading']),q['priv']),'forward')
    def test_side_route_turn_is_not_mistaken_for_turning_away_failure(self):
        q=dict(action='forward',target=[0,.2,2],route=dict(offset=-30))
        self.assertIsNone(pickup_failure('turn_left',q,self.s,dict(ray=None),[]))
        q['route']['offset']=0
        self.assertEqual(pickup_failure('turn_left',q,self.s,dict(ray=None),[]),'student_turn_away_from_current_log_drop')
    def test_two_high_obstruction_still_rejected(self):
        self.grid[grid_index(0,0,1)]=4;self.grid[grid_index(0,2,1)]=2
        self.assertIsNone(forward_path(self.s,dict(grid=self.grid)))
    def test_harvesting_before_drop_appears_is_not_pickup_failure(self):
        history=[dict(action='chop',log_delta=0,displacement=0,drop_visible=False,unproductive_action=False)]*2
        q=dict(action='forward',target=[0,.2,2])
        self.assertIsNone(pickup_failure('chop',q,self.s,dict(ray=dict(type='log')),history))
if __name__=='__main__':unittest.main()
