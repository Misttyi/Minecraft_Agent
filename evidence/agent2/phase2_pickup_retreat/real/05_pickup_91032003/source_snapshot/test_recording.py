import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from .runtime import write
class RecordingTests(unittest.TestCase):
    def test_transient_rename_denial_retries_atomic_write(self):
        original=Path.replace;calls=[]
        def replace(src,dst):
            calls.append(1)
            if len(calls)<3:raise PermissionError('simulated reader')
            return original(src,dst)
        with tempfile.TemporaryDirectory() as td,patch.object(Path,'replace',replace),patch('time.sleep'):
            p=Path(td)/'ledger.json';write(p,dict(macros=7))
            self.assertEqual(json.loads(p.read_text()),dict(macros=7));self.assertEqual(len(calls),3)
    def test_persistent_denial_still_fails_and_keeps_old_ledger(self):
        with tempfile.TemporaryDirectory() as td,patch.object(Path,'replace',side_effect=PermissionError('persistent')) as m,patch('time.sleep'):
            p=Path(td)/'ledger.json';p.write_text('{"macros":6}')
            with self.assertRaises(PermissionError):write(p,dict(macros=7))
            self.assertEqual(json.loads(p.read_text()),dict(macros=6));self.assertEqual(m.call_count,50)
if __name__=='__main__':unittest.main()
