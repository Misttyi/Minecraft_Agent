import unittest
import numpy as np
from mc_rl import privileged as p
from mc_rl.features import snapshot
from mc_rl.macros import action_mask,MACRO_INDEX
from .corrections import CorrectionExpert,visible_candidate
from .typed_privileged import install

class RepairTests(unittest.TestCase):
    def setUp(self):
        self.s=snapshot({});self.s.update(x=.5,y=64.,z=.5,pitch=0.,yaw=0.,stuck=0.)
        self.grid=np.ones(3969,dtype=int)
        for x in range(-10,11):
            for z in range(-10,11):self.grid[p.grid_index(x,-1,z)]=4
        self.pov=np.zeros((64,64,3),np.uint8);self.mask=action_mask(self.s)
    def query(self,priv):return CorrectionExpert().query(self.s,priv,self.pov,self.mask,'goal:gathering')
    def log(self,dx=0,dz=3):
        self.grid[p.grid_index(dx,1,dz)]=2
        return dict(logs=[(dx,1.5,dz)],entities=[],grid=self.grid,ray=None)
    def test_visible_target_approach(self):self.assertEqual(self.query(self.log())['action'],'forward')
    def test_obstruction_rejected(self):
        priv=self.log();self.grid[p.grid_index(0,1,1)]=4
        self.assertIsNone(self.query(priv)['action'])
    def test_behind_rejected(self):self.assertIsNone(self.query(self.log(dz=-3))['action'])
    def test_grid_missing_abstains(self):self.assertIsNone(self.query(dict(logs=[(0,1.5,3)]))['action'])
    def test_history_independence(self):
        ex=CorrectionExpert();priv=self.log();a=ex.query(self.s,priv,self.pov,self.mask,'goal:gathering')
        ex.attempts=100;ex.blacklist={'all'};ex.no_progress=100;ex.chops=100
        self.assertEqual(a,ex.query(self.s,priv,self.pov,self.mask,'goal:gathering'))
    def test_mask_respected(self):
        self.mask[MACRO_INDEX['forward']]=False
        self.assertIsNone(self.query(self.log())['action'])
    def test_chop_requires_ray(self):
        priv=self.log(dz=2);priv['ray']=dict(hit='block',type='log',distance=1.5)
        self.assertEqual(self.query(priv)['action'],'chop')
    def test_stationary_turns_do_not_veto_clear_path(self):
        self.s['stuck']=3;self.assertEqual(self.query(self.log())['action'],'forward')
    def test_real_clear_path_after_stationary_chop(self):
        import json
        from pathlib import Path
        from .corrections import clear_forward
        f=Path(__file__).resolve().parent/'real/01_91032003/boundaries.jsonl'
        rows=[json.loads(l) for l in f.read_text().splitlines()]
        for row in rows[7:10]:
            self.assertGreater(row['state_before']['stuck'],2)
            self.assertTrue(clear_forward(row['state_before'],row['priv']))
    def test_drop_identity_and_meat_compatibility(self):
        before=p.summarize_privileged(dict(logs=[],entities=[dict(name='beef',dx=4,dy=0,dz=0)]))
        old=dict(p.ENTITY_CODES);install()
        self.assertTrue(all(p.ENTITY_CODES[k]==v for k,v in old.items()))
        after=p.summarize_privileged(dict(logs=[],entities=[dict(name='beef',dx=4,dy=0,dz=0),dict(name='log',dx=2,dy=0,dz=0)]))
        for k,v in before.items():
            if k!='entities':self.assertEqual(after[k],v)
        self.assertEqual(after['nearest_drop'],4);self.assertEqual(after['nearest_log_drop'],2)
        table=np.zeros((24,5),np.float32);table[0]=[17,0,0,3,1]
        self.assertEqual(p.extract(dict(priv_grid=self.grid,priv_entities=table))['entities'][0]['name'],'log')
    def test_generic_item_never_claimed_log(self):
        self.s['pitch']=25
        self.assertIsNone(self.query(dict(grid=self.grid,entities=[dict(name='item',dx=0,dy=0,dz=3)]))['action'])

if __name__=='__main__':unittest.main()
