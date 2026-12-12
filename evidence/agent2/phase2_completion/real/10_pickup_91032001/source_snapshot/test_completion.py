import unittest
from evidence.agent2.phase2_pickup_retreat.test_expert import Tests as Fixtures
from .expert import retreat,pickup_route
class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.f=Fixtures();self.f.setUp()
    def test_hidden_enemy_does_not_change_initial_visible_response(self):
        f=self.f;p=f.priv(dict(name='Zombie',dx=2,dy=0,dz=2))
        original=retreat(f.s,p,f.pov,f.mask)
        p['entities'].append(dict(name='Zombie',dx=-2,dy=0,dz=-2))
        altered=retreat(f.s,p,f.pov,f.mask)
        self.assertIsNotNone(original['roi'])
        self.assertEqual(original['action'],altered['action'])
        self.assertEqual(original['routes'],altered['routes'])
    def test_separated_expert_keeps_moving_on_verified_path(self):
        f=self.f;p=dict(grid=f.grid,entities=[])
        self.assertEqual(retreat(f.s,p,f.pov,f.mask,True)['action'],'forward')
        self.assertIsNone(retreat(f.s,p,f.pov,f.mask,False)['action'])
    def test_recorded_obstacle_loop_uses_small_consistent_inspection(self):
        import gzip,json,numpy as np
        from pathlib import Path
        h=Path(__file__).resolve().parent/'controlled/07_night_obstacle'
        with gzip.open(h/'steps.jsonl.gz','rt') as f:r=[json.loads(l) for l in f]
        with np.load(h/'observations.npz') as z:p=z['pov'];m=z['mask']
        for i in (9,10,11,12):
            q=retreat(r[i]['state_before'],r[i]['priv'],p[i],m[i],True)
            self.assertEqual(q['action'],'turn_left')
            self.assertEqual(q['reason'],'bounded_left_inspection_of_new_corridor')
if __name__=='__main__':unittest.main()
