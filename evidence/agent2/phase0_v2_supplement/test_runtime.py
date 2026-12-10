"""Meaningful negative, failure and controller tests. No real environment is permitted."""
import json,os,sys,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .record import H,OUT
from .runtime import authorize,supervise,Lock,remaining,reserve_macro,source_hashes
from .live_io import write_json
from .controller import SupplementTeacher
from .verify import validate_record
from mc_rl.features import snapshot
from mc_rl.tasks import get_task

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tag='suite_'+str(time.time_ns())
        cls.root=H/'runtime_mock'/cls.tag;cls.root.mkdir(parents=True)

    def test_missing_registration_blocks_before_any_creation(self):
        ledger=H/'live_accounting/ledger.json'
        before=ledger.read_bytes() if ledger.exists() else None
        with patch('evidence.agent2.phase0_v2_supplement.runtime.Lock') as lock:
            with patch('pathlib.Path.read_text',return_value=json.dumps(dict(status='pending_project_owner'))):
                with self.assertRaisesRegex(RuntimeError,'not registered'):
                    supervise('minerl',720100)
            lock.assert_not_called()
        self.assertEqual(ledger.read_bytes() if ledger.exists() else None,before)

    def test_approval_must_bind_code_plan_budget_and_reservations(self):
        good=dict(status='confirmed',confirmed_by='synthetic_fixture_only',confirmation_reference='unit_test_not_real_approval',
                  entrypoint='evidence.agent2.phase0_v2_supplement.runtime',source_hashes=source_hashes(),
                  actual_limits=dict(reset_attempts=2,teacher_macro_decisions=10,wall_seconds=60,concurrency=1),
                  unpublished_world_reservations_checked=True)
        variants=[dict(good,source_hashes={}),dict(good,actual_limits={}),dict(good,unpublished_world_reservations_checked=False)]
        for fixture in variants:
            # In-memory only: never write a synthetic confirmation into registration.json.
            with patch('pathlib.Path.read_text',return_value=json.dumps(fixture)):
                with self.assertRaises((RuntimeError,ValueError)):authorize()

    def test_lock_rejects_concurrent_process(self):
        p=self.root/'lock_test'
        with Lock(p):
            with self.assertRaises(FileExistsError):
                with Lock(p):pass
        self.assertFalse(p.exists())

    def test_macro_reservation_survives_reopen_and_never_exceeds_limit(self):
        p=self.root/'budget_fixture.json';now=time.time()
        ledger=dict(started=now,limits=dict(wall_seconds=100,teacher_macro_decisions=2),reserved_macros=0,
                    attempts={'x':dict(deadline=now+100,reserved_macros=0)})
        write_json(p,ledger)
        self.assertTrue(reserve_macro(p,'x',5));self.assertTrue(reserve_macro(p,'x',5))
        self.assertFalse(reserve_macro(p,'x',5))
        self.assertEqual(json.loads(p.read_text())['reserved_macros'],2)
        with self.assertRaises(RuntimeError):remaining(ledger,now-1)
        ledger['started']=now-101;write_json(p,ledger)
        with self.assertRaises(TimeoutError):reserve_macro(p,'x',5)

    def test_normal_pipeline_eight_actions_nine_boundaries(self):
        name=self.tag+'_normal';row=supervise('mock',720100,name,wall=30,macros=8)
        self.assertEqual(row['completed_macros'],8);self.assertEqual(row['reserved_macros'],8)
        folder=H/'runtime_mock'/name/'001_720100';d,b,m=validate_record(folder)
        self.assertEqual(len(m['trace']),9)
        self.assertTrue(all(a['eligibility']=='diagnostic' for a in m['actions']))
        self.assertTrue(all(t['clock']=='survival_steps' and 'survival_steps' in t['base_info'] for t in m['trace'][1:]))
        with self.assertRaisesRegex(RuntimeError,'macro cap'):
            supervise('mock',720100,name,wall=30,macros=8)

    def test_failed_reset_counts_and_cap_blocks_third_attempt(self):
        name=self.tag+'_reset'
        for i in (1,2):
            a=supervise('mock',720101,name,simulate='reset_error',wall=30,macros=8)
            self.assertEqual(a['status'],'error');self.assertEqual(a['reserved_macros'],0)
            self.assertEqual(a['completed_macros'],0)
        with self.assertRaisesRegex(RuntimeError,'reset or wall cap'):
            supervise('mock',720101,name,simulate='reset_error',wall=30,macros=8)

    def test_step_failure_keeps_initial_frame_and_pending_dispatch(self):
        name=self.tag+'_step';a=supervise('mock',720102,name,simulate='step_error',wall=30,macros=8)
        self.assertEqual(a['reserved_macros'],1);self.assertEqual(a['completed_macros'],0)
        self.assertEqual(a['pending_dispatch'],1)
        d,b,m=validate_record(H/'runtime_mock'/name/'001_720102')
        self.assertEqual(len(m['trace']),1);self.assertEqual(len(d['labels']),0)

    def test_watchdog_covers_hung_reset(self):
        start=time.monotonic();name=self.tag+'_hang'
        a=supervise('mock',720103,name,simulate='hang_reset',wall=2,macros=8)
        self.assertEqual(a['status'],'wall_timeout');self.assertLess(time.monotonic()-start,12)
        self.assertEqual(a['completed_macros'],0)
        self.assertIsNotNone(a['worker_exit'])

    def test_low_food_first_find_at_8999_9000_and_night(self):
        for tick in (8999,9000,13000):
            t=SupplementTeacher(720100);t.reset(get_task('survive_day'))
            s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword')
            action=t.act(s,{},SimpleNamespace(ticks=tick),SimpleNamespace())
            self.assertEqual(t.intent['phase_id'],'find')
            self.assertEqual(t.intent['eligibility'],'candidate')
            self.assertEqual(t.outcomes[0]['meat'],0)

    def test_public_scan_cannot_turn_toward_hidden_target(self):
        actions=[]
        for hidden_x in (-12,12):
            t=SupplementTeacher(720100);t.reset(get_task('survive_day'))
            s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword')
            actions.append(t.act(s,{'entities':[dict(name='Rabbit',dx=hidden_x,dy=0,dz=2)]},SimpleNamespace(ticks=9000),SimpleNamespace()))
        self.assertEqual(actions[0],actions[1])

    def test_all_five_hidden_targets_remain_teacher_only(self):
        from mc_rl.privileged import ANIMALS
        for species in ANIMALS:
            t=SupplementTeacher(720100);t.reset(get_task('survive_day'));t.hunt_started=9000;t.search_steps=4
            s=snapshot({});s.update(food=15,wooden_sword=1,hand='wooden_sword')
            t.act(s,{'entities':[dict(name=species,dx=10,dy=0,dz=2)]},SimpleNamespace(ticks=9008),SimpleNamespace())
            self.assertEqual(t.intent['eligibility'],'teacher_only');self.assertEqual(t.intent['phase_id'],'track')

    def test_partial_macro_preserves_returned_substep(self):
        from .live_io import Capture,finalize
        from mc_rl.macros import MACROS
        folder=self.root/'partial_macro';folder.mkdir()
        env=Capture('mock',folder,SupplementTeacher(720100))
        try:
            obs=env.reset('survive_day',720100);env.persist_boundary(obs)
            original=env.base.step
            def step(action):
                if env.base.n:raise RuntimeError('injected after first physical substep')
                return original(action)
            env.base.step=step
            with self.assertRaisesRegex(RuntimeError,'physical substep'):
                env.step(MACROS.index('dig_down'))
            self.assertEqual(len(list((folder/'substeps').glob('*.npz'))),1)
            self.assertEqual(len(list((folder/'substeps').glob('*.json'))),1)
            self.assertEqual(len(list((folder/'boundaries').glob('*.npz'))),1)
        finally:env.close()

    def test_ten_meats_choose_legal_consumption_and_full_food_does_not(self):
        from mc_rl.features import MEAT_ITEMS
        for meat in MEAT_ITEMS:
            t=SupplementTeacher(720100);t.reset(get_task('survive_day'))
            s=snapshot(dict(inventory={meat:2,'wooden_sword':1},
                            equipped_items={'mainhand':{'type':meat}},life_stats={'food':15}))
            self.assertEqual(t.act(s,{},SimpleNamespace(ticks=100),SimpleNamespace()),'eat')
            self.assertEqual(t.intent['eligibility'],'candidate')
            s['food']=20
            self.assertNotEqual(t.act(s,{},SimpleNamespace(ticks=108),SimpleNamespace()),'eat')

if __name__=='__main__':unittest.main()
