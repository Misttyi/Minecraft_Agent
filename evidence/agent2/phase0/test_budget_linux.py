"""Check the Linux recorder with only the mock environment, including failure after dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json
from evidence.agent2.phase0.collect_v2 import run
from evidence.agent2.phase0.common import arrays,replay
from mc_rl.task_env import TaskEnv

class BudgetTests(TestCase):
    def test_limit_replay_and_repeat(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)
            run('mock',61240,f)
            state=json.loads((f/'ledger.json').read_text())['attempts']['61240']
            self.assertEqual((state['kind'],state['split'],state['reserved_macros'],state['observed_ticks']),('mock','diagnostic',4,32))
            self.assertEqual(len(arrays(f/'combat_61240.npz')['labels']),4)
            trace,frames,_=replay(f/'replays/combat_61240.npz')
            self.assertEqual(len(trace),len(frames))
            self.assertEqual(len(trace),5)
            with self.assertRaisesRegex(ValueError,'reset already reserved'):
                run('mock',61240,f)
    def test_failure_is_charged(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)
            with patch.object(TaskEnv,'step',side_effect=RuntimeError('dispatch failed')):
                with self.assertRaisesRegex(RuntimeError,'dispatch failed'):
                    run('mock',61240,f)
            state=json.loads((f/'ledger.json').read_text())['attempts']['61240']
            self.assertEqual((state['status'],state['reserved_macros'],state['observed_ticks']),('failed',1,0))

if __name__=='__main__': main()
