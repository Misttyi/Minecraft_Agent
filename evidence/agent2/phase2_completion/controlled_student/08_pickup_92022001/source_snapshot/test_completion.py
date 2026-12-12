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
if __name__=='__main__':unittest.main()
