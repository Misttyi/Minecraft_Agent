"""Protect R11 behavior and reproduce the new017 craft-preparation cutoff."""
import json,unittest
from . import test_controller_revision11 as prior
from .controller_revision11 import SupplementTeacher as Before
from .controller_revision12 import SupplementTeacher
from .record import H,OUT
from mc_rl.tasks import get_task
from mc_rl.macros import MACROS,action_mask

class Revision12Tests(prior.RestorationTests):
 def teacher(self,seed=720115):
  t=SupplementTeacher(seed);t.reset(get_task('survive_day'));return t
 def test_second_training_world_prioritizes_full_chain_when_sheep_absent(self):
  s=prior.snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword',ticks=3000)
  t=self.teacher(720116);t.mem=self.mem();t.hunt_started=3000;t.search_steps=4
  p=dict(entities=[dict(name='Cow',dx=0,dy=0,dz=3)],ray=None);a=t.hunt(s,p)
  self.assertNotEqual(t.intent['phase_id'],'find');self.assertTrue(action_mask(s)[MACROS.index(a)])
 def test_recorded_prepared_wood_is_allowed_to_finish_tools(self):
  f=json.loads((H/'restoration/r12_fixture.json').read_text(encoding='utf8'))
  b=self.boundary(f['episode_id'],f['boundary']);s=b['state'];p=b['diagnostic']['priv'];m=self.mem(b['ticks'])
  self.assertGreaterEqual(s['log']+s['crafting_table'],5);self.assertGreaterEqual(b['ticks'],2000)
  old=Before(720115);old.reset(get_task('survive_day'));old.act(s,p,m,self.tracker());self.assertEqual(old.intent['skill_id'],'navigation')
  t=self.teacher();a=t.act(s,p,m,self.tracker());self.assertEqual(t.intent['skill_id'],'crafting')
  self.assertTrue(action_mask(s)[MACROS.index(a)])
  t=self.teacher();t.act(s,p,self.mem(3200),self.tracker());self.assertEqual(t.intent['skill_id'],'navigation')

if __name__=='__main__':unittest.main()
