import unittest
from types import SimpleNamespace
import numpy as np
from mc_rl.macros import MACROS,expand
from mc_rl.tasks import get_task
from .data import D,world,readlines
from .expert import Teacher,project
from .query import suggest

class TestRealCases(unittest.TestCase):
    def case(self,slot,step):
        m,x,pairs=world(D/'raw'/str(96241700+slot))
        _,_,a,_,b,n=pairs[step]
        t=Teacher(m['seed'])
        t.reset(get_task(m['task']))
        t.mem=SimpleNamespace(last_macro=pairs[step-1][2] if step else None,ticks=b['state']['ticks'])
        t.packet=b['packet']
        t.mine_steps=sum(row[3]['intent']=='sample_layer' for row in pairs[:step])
        return t,b['state'],dict(ray=b['ray'],grid=x['grid'][step]),a,n

    def test_aim_and_release(self):
        t,s,p,a,n=self.case(7,181)
        chosen,meta=t.pursue(s,p)
        self.assertEqual(a,chosen)
        self.assertEqual(expand(a,s,8),[{'attack':1},{}])
        uuid=meta['target']['id']
        self.assertTrue(any(e['id']==uuid and e['life']==0 for e in n['packet']['entities']))

    def test_no_unseen_steering(self):
        t,s,p,a,n=self.case(7,165)
        # Real frame during reacquisition. No projected animal. Test without history.
        t.home=s['x'],s['z']
        self.assertEqual(t.pursue(s,p)[1]['intent'],'scan')

    def test_drop_not_leather(self):
        t,s,p,a,n=self.case(7,182)
        t.expected='beef'
        chosen,meta=t.pursue(s,p)
        self.assertEqual((chosen,meta['target']['name']),('forward','beef'))
        self.assertEqual(n['state']['beef']-s['beef'],3)
        self.assertFalse(any(x.get('type')=='beef' for x in n['packet']['entities']))

    def test_no_eating_while_full(self):
        t,s,p,a,n=self.case(7,183)
        from mc_rl.macros import action_mask
        self.assertEqual(s['food'],20)
        self.assertFalse(action_mask(s)[MACROS.index('eat')])

    def test_ore_removal_before_inventory(self):
        t,s,p,a,n=self.case(23,367)
        chosen,meta=t.light(s,p,SimpleNamespace())
        self.assertEqual((chosen,meta['intent']),('chop','mine_coal'))
        self.assertEqual(n['state']['coal'],0)
        _,ss,pp,_,_=self.case(23,368)
        self.assertTrue(t.coal_observation(ss,pp,'chop')['ore_removed'])
        t,s,p,a,n=self.case(23,371)
        chosen,meta=t.light(s,p,SimpleNamespace())
        self.assertEqual((chosen,meta['target']['name']),('forward','coal'))
        self.assertEqual(n['state']['coal'],1)

    def test_hard_block_not_coal(self):
        t,s,p,a,n=self.case(11,501)
        self.assertEqual(t.packet['los']['type'],'iron_ore')
        self.assertEqual(t.light(s,p,SimpleNamespace())[1]['intent'],'hard_block')

    def test_basic_routes_on_archived_spawn(self):
        from mc_rl.tasks import TaskTracker
        from mc_rl.features import EpisodeMemory
        from mc_rl.privileged import extract
        from mc_rl.macros import action_mask
        m,x,pairs=world(D/'raw/96241707')
        b=pairs[0][4]
        s=b['state']
        p=extract({'priv_grid':x['grid'][0],'location_stats':{k+'pos':s[k] for k in 'xyz'}})
        p['ray']=b['ray']
        for name in ('explore','wood','craft','tools','shelter','nightfall','survive_day'):
            teacher=Teacher(m['seed'])
            teacher.reset(get_task(name))
            mem=EpisodeMemory()
            mem.observe(s)
            tracker=TaskTracker(get_task(name))
            tracker.start(s,mem)
            action,meta=teacher.decide(SimpleNamespace(state=s,priv=p,mem=mem,tracker=tracker),b['packet'])
            self.assertEqual(meta['intent'],'base_'+name)
            self.assertTrue(action_mask(s)[MACROS.index(action)])

    def test_refusal_on_validation_or_different_input(self):
        ann=readlines(D/'annotations.jsonl')
        for split in ('train','validation'):
            r=next(a for a in ann if a['split']==split and a['condition']=='hunting/strike')
            with np.load(r['path'],allow_pickle=False) as z:
                x=[z[k][r['row']] for k in ('pov','vec','mask')]
                result=suggest(*x,condition=r['condition'])
                self.assertEqual('action' in result,split=='train')
                x[0][0,0,0]^=1
                self.assertIn('refusal',suggest(*x,condition=r['condition']))

if __name__=='__main__':unittest.main()
