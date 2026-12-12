"""Regression against the actual new execution, no Minecraft launch."""
import json,unittest
from pathlib import Path
import numpy as np
from .corrections import CorrectionExpert,forward_path
from mc_rl.macros import action_mask
H=Path(__file__).resolve().parent
def rows(name):return [json.loads(l) for l in (H/'real'/name/'completed.jsonl').read_text().splitlines()]
class RecordedCases(unittest.TestCase):
    def test_step_then_typed_pickup_reproduces_recorded_primitives(self):
        data=rows('02_91032003')
        for r in data[3:]:
            a=np.load(H/'real/02_91032003'/('pre_%06d.npz'%r['index']))
            q=CorrectionExpert().query(r['state_before'],r['priv'],a['pov'],a['mask'],r['condition'],True)
            self.assertEqual(q['action'],r['action']);self.assertEqual(q['kind'],'log_drop')
        self.assertEqual(data[-1]['log_delta'],1)
        self.assertEqual(forward_path(data[4]['state_before'],data[4]['priv']),'forward_jump')
    def test_public_candidate_is_history_independent(self):
        r=rows('02_91032003')[0];a=np.load(H/'real/02_91032003/pre_000000.npz');ex=CorrectionExpert()
        q=ex.query(r['state_before'],r['priv'],a['pov'],a['mask'],r['condition'])
        ex.attempts=999;ex.blacklist={'all'};ex.no_progress=999
        self.assertEqual(q,ex.query(r['state_before'],r['priv'],a['pov'],a['mask'],r['condition']))
        self.assertEqual(q['action'],'turn_right')
    def test_failure_evidence_distinguishes_hit_air_code_from_no_hit(self):
        first=rows('01_91032003')[0];second=rows('02_91032003')[0]
        self.assertEqual(first['priv']['ray']['hit'],'block');self.assertEqual(first['priv']['ray']['type'],'air')
        self.assertIsNone(second['priv']['ray'])
        # Verify the actual recorder contains the strict gate, without importing
        # its WSL-only frozen runtime dependencies on Windows.
        import ast
        t=ast.parse((H/'runtime.py').read_text())
        gates=[n for n in ast.walk(t) if isinstance(n,ast.If) and any(isinstance(c,ast.Constant) and c.value=='student_chop_no_ray_hit' for c in ast.walk(n))]
        gate=min(gates,key=lambda n:n.end_lineno-n.lineno)
        expr=compile(ast.Expression(gate.test),'<failure-gate>','eval')
        self.assertFalse(eval(expr,{},dict(student='chop',ray=first['priv']['ray'])))
        self.assertTrue(eval(expr,{},dict(student='chop',ray=second['priv']['ray'] or {})))
if __name__=='__main__':unittest.main()
