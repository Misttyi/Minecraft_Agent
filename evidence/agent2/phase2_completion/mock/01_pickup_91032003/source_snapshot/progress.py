"""Stop repeated stationary inspection without canceling the planned exit move."""
def stationary_inspection_exhausted(history,next_action):
    return (next_action not in ('forward','forward_jump','back','sprint_jump')
        and len(history)>=4 and all(h['displacement']<.15 for h in history[-4:]))
