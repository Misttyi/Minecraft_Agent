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
    def test_recorded_obstacle_loop_finds_checked_lateral_exit(self):
        import gzip,json,numpy as np
        from pathlib import Path
        h=Path(__file__).resolve().parent/'controlled/09_night_obstacle'
        with gzip.open(h/'steps.jsonl.gz','rt') as f:r=[json.loads(l) for l in f]
        with np.load(h/'observations.npz') as z:p=z['pov'];m=z['mask']
        q=retreat(r[5]['state_before'],r[5]['priv'],p[5],m[5],True)
        self.assertEqual(q['action'],'turn_right_big')
        self.assertEqual(q['escape_route']['heading'],-90)
        self.assertEqual(q['escape_route']['path_action'],'forward')
        self.assertGreater(q['escape_route']['separation_dot'],0)
if __name__=='__main__':unittest.main()
