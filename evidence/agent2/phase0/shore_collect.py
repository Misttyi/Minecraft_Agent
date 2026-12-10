"""Bounded shore lessons: reuse the historical legal setup controller and mark every setup action."""
import argparse
import hashlib
import time
from pathlib import Path
from evidence.agent2.phase0 import collect_v2 as recorder
from evidence.agent2.dagger01.collect import Lesson

REV = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
BaseTeacher, BaseEnv, base_extras = recorder.Expert, recorder.TaskEnv, recorder.extras


class ShoreTeacher(BaseTeacher):
    def reset(self, task):
        super().reset(task)
        self.lesson = Lesson('shore_entry', False)
        self.arranging = False

    def act(self, state, priv, mem, tracker):
        self.mem = mem
        move = self.lesson.setup_move(self.env) if (priv or {}).get('grid') is not None else None
        self.arranging = move is not None
        return move if move is not None else super().act(state, priv, mem, tracker)


class ShoreEnv(BaseEnv):
    def reset(self, *args, **kwargs):
        self.expert.env = self
        return super().reset(*args, **kwargs)


def details(env, packet):
    d=base_extras(env,packet)
    d.update(shore_controller_sha256=REV,lesson_stage='setup_departure' if env.expert.arranging else 'teacher')
    return d


def persist_with_retry(write, path, state):
    # A Windows reader may briefly prevent atomic replacement on a WSL mount.
    # Repeat only the same ledger write; no reset, step or extra debit is retried.
    for retry in range(8):
        try:
            return write(path,state)
        except PermissionError:
            if retry==7: raise
            time.sleep(.05*(retry+1))


def run(kind, seed, folder):
    # Only this process is configured. The project teacher, environment and older recorder stay immutable.
    recorder.Expert,recorder.TaskEnv,recorder.extras = ShoreTeacher,ShoreEnv,details
    original_commit=recorder.commit
    recorder.commit=lambda path,state:persist_with_retry(original_commit,path,state)
    try:
        recorder.run(kind,seed,folder)
    finally:
        recorder.commit=original_commit
        recorder.Expert,recorder.TaskEnv,recorder.extras = BaseTeacher,BaseEnv,base_extras


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['minerl','mock'])
    p.add_argument('seed',type=int)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    run(a.kind,a.seed,a.output or (recorder.REAL if a.kind=='minerl' else recorder.HERE/'shore_mock'))
