"""运行原测试和4号回归测试，将实际结果保存为JSON。"""
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'tests.test_survival', 'tests.test_mc_rl', 'presentation.test_agent4'])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=[(str(t), why) for t, why in result.skipped],
                  successful=result.wasSuccessful(), torch=torch.__version__, output=stream.getvalue())
    dest = ROOT / 'presentation/validation_result.json'
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(stream.getvalue())
    print('Saved:', dest)
    sys.exit(0 if result.wasSuccessful() else 1)
