"""Experimental teacher only. The project online Expert remains unchanged."""

from mc_rl.expert import Expert
from mc_rl.visible_wood import WoodLesson


class Candidate(Expert):
    def reset(self, task):
        super().reset(task)
        self.lesson = WoodLesson()

    def chop_toward(self, state, priv, kinds=("log",)):
        if (
            self.task.name in ("wood", "survive_day")
            and kinds == ("log",)
            and (priv or {}).get("grid") is not None
        ):
            return self.lesson.choose(state, priv)
        return super().chop_toward(state, priv, kinds)


class RecoveryCandidate(Candidate):
    """Start visible-wood recovery only after two executed misses before the first log."""

    def reset(self, task):
        super().reset(task)
        self.previous = None
        self.misses = 0
        self.recovering = False

    def act(self, state, priv, mem, tracker):
        import numpy as np

        grid = (priv or {}).get("grid")
        if self.task.name in ("wood", "survive_day") and grid is not None:
            ray = priv.get("ray") or {}
            # Absolute log-cell set; count an off-target strike only while the player
            # stayed on the same tile and no observed timber changed.
            import math

            tile = tuple(math.floor(state[k]) for k in ("x", "y", "z"))
            mark = (tile, (np.asarray(grid) == 2).tobytes())
            if self.previous is not None:
                tick, before, stock, off = self.previous
                if tick != state["ticks"]:
                    lost = (
                        mem.last_macro in ("attack", "chop")
                        and off
                        and before == mark
                        and stock == state["log"] == 0
                    )
                    self.misses = self.misses + 1 if lost else 0
                    if self.misses >= 2:
                        self.recovering = True
            self.previous = (
                state["ticks"],
                mark,
                state["log"],
                ray.get("type") != "log" or ray.get("distance", 99) > 4,
            )
            if state["log"] > 0:
                self.recovering = False
        return super().act(state, priv, mem, tracker)

    def chop_toward(self, state, priv, kinds=("log",)):
        if self.recovering:
            return super().chop_toward(state, priv, kinds)
        return Expert.chop_toward(self, state, priv, kinds)
