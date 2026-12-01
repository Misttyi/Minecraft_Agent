"""Python3.8游戏进程。协议stdout，诊断stderr，学生网络不进入此进程。"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Pipe:
    def __init__(self):
        self.reader = sys.stdin.buffer
        self.writer = sys.stdout.buffer

    def recv(self):
        return pickle.load(self.reader)

    def send(self, value):
        pickle.dump(value, self.writer, protocol=4)
        self.writer.flush()

    def close(self):
        pass


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--spec', required=True)
    p.add_argument('--index', type=int, default=0)
    args = p.parse_args()
    spec = json.loads(args.spec)
    os.environ['JAVA_HOME'] = '/opt/minecraft-agent4/env38'
    os.environ['PATH'] = os.environ['JAVA_HOME'] + '/bin:' + os.environ['PATH']
    pipe = Pipe()
    with contextlib.redirect_stdout(sys.stderr):
        if spec.get('kind') == 'minerl':
            import minerl  # 先检查wheel；缺失时立即退出，不重试五次游戏reset
            from mc_rl.display import ensure_display
            ensure_display(force_new=True)
            spec['display'] = os.environ.get('DISPLAY')
        from mc_rl.vec_env import _worker
        _worker(pipe, args.index, spec)
