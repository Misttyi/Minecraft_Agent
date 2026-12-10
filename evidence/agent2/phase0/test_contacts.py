from unittest import TestCase
from evidence.agent2.phase0.live_events import contacts, hit

def row(x=0, ex=2, life=20, mob_life=20, uid='a', action='noop', intent=None, nearest=None):
    e=dict(id=uid,name='Zombie',life=mob_life,x=ex,y=64,z=0)
    return dict(x=x,y=64,z=0,life=life,macro=action,corrective_intent=intent,threat_id='a',
                nearest_hostile=abs(x-ex) if nearest is None else nearest,
                hostile_entities=[e],ray='entity:Zombie@2.0')

class ContactTests(TestCase):
    def test_observed_hit(self):
        self.assertEqual(hit(row(),row(action='attack',mob_life=18)),'a')
    def test_different_id_swing_disappearance(self):
        for b in [row(action='attack',uid='b',mob_life=5),row(action='attack'),
                  dict(row(action='attack'),hostile_entities=[]),row(action='forward',mob_life=1)]:
            self.assertIsNone(hit(row(),b))
    def test_observed_retreat(self):
        t=[row()]+[row(x=-n,intent='retreat',action='sprint_jump') for n in (1,3,6,7,8,9)]
        self.assertTrue(contacts(t)[0]['success'])
        t[-1]['life']=18
        self.assertFalse(contacts(t)[0]['success'])
    def test_disappearance_or_other_enemy(self):
        t=[row()]+[row(x=-n,intent='retreat',uid='b',action='sprint_jump') for n in (1,3,6,7,8,9)]
        self.assertFalse(contacts(t)[0]['success'])
        for r in t[1:]:
            r['hostile_entities'][0]['id']='a'
            r['nearest_hostile']=2
        self.assertFalse(contacts(t)[0]['success'])
