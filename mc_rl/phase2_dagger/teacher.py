"""Sidecar adapter around the frozen Phase 0 supplement teacher.

The teacher only ever runs inside the collector process.  It is given its own
EpisodeMemory and TaskTracker that mirror the *actually executed* trajectory,
so a shadow query never mutates the student runtime state.
"""

from __future__ import annotations

from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import extract
from mc_rl.tasks import get_task

from mc_rl.phase2_dagger.teacher_controller import SupplementTeacher


class TeacherSidecar:
    def __init__(self, seed=0):
        self.teacher = SupplementTeacher(seed=seed)
        self.task = get_task("survive_day")
        self.reset()

    def reset(self):
        self.teacher.reset(self.task)
        self.mem = EpisodeMemory()
        self.tracker = None
        self._prev_state = None
        self._prev_macro = None
        self._prev_tick = None

    def _tracker(self):
        from mc_rl.tasks import TaskTracker

        if self.tracker is None:
            self.tracker = TaskTracker(self.task)
        return self.tracker

    def begin_boundary(self, raw, tick, last_macro):
        """Prepare the teacher for a query at a macro boundary pre-state."""
        self.mem.ticks = int(tick)
        self.mem.last_macro = last_macro or "noop"
        state = snapshot(raw, self.mem)
        if self.mem.spawn is None:
            self.mem.observe(state)
        self._prev_state = state
        return state, extract(raw)

    def settle_previous(self, raw_after, macro, ticks_delta, priv_after=None):
        """Feed the actually executed macro result into the teacher tracker."""
        if macro is None or self._prev_state is None:
            return
        state_after = snapshot(raw_after, self.mem)
        tracker = self._tracker()
        if tracker.state is None:
            tracker.start(self._prev_state, self.mem)
        if priv_after is None:
            priv_after = extract(raw_after)
        tracker.update(state_after, macro, max(0, int(ticks_delta)),
                       privileged=priv_after)

    def query(self, raw, tick, last_macro):
        """Return (state, priv, action_name, intent_dict)."""
        state, priv = self.begin_boundary(raw, tick, last_macro)
        action = self.teacher.act(state, priv, self.mem, self._tracker())
        intent = dict(self.teacher.intent) if getattr(self.teacher, "intent", None) else None
        return state, priv, action, intent
