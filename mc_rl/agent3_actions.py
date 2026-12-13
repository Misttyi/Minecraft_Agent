"""Action contract at the last macro boundary, after routing and overrides."""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from mc_rl.macros import MACRO_INDEX, MACROS
from mc_rl.dagger14_memory import WINDOW


@dataclass
class Transition:
    tick: int
    condition: str
    vec: np.ndarray
    pov: np.ndarray
    course: torch.Tensor
    effective: torch.Tensor
    support: torch.Tensor
    proposed: int
    action: int
    old_logp: float
    probabilities: torch.Tensor
    context: Optional[Tuple[torch.Tensor, ...]]
    boundary: int

    @property
    def actor_eligible(self):
        return self.context is not None and int(self.support.sum()) > 1


def history(frames):
    n = len(frames)
    seq = [frames[0]] * (WINDOW-n) + list(frames)
    return (*[torch.stack([row[k] for row in seq])[None].detach().clone() for k in range(2,6)],
            torch.tensor([[row[6] for row in seq]]), torch.arange(WINDOW)[None] >= WINDOW-n,
            torch.tensor([seq[-1][1]]))


def distribution(actor, record):
    """Frozen support and routing, differentiable temporal logits for eligible steps."""
    if not record.actor_eligible:
        return Categorical(logits=torch.zeros(33).masked_fill(~record.support, -torch.inf))
    if actor.training:
        raise ValueError("Keep dropout off with actor.eval(), including during gradient replay")
    device = next(actor.parameters()).device
    logits = actor(*(x.to(device) for x in record.context))[0][0]
    # Retain a prior for the closed-loop action on this exact support.
    bias = torch.zeros_like(logits)
    bias[record.proposed] = 2.
    return Categorical(logits=(logits * .25 + bias).masked_fill(~record.support.to(device), -torch.inf))


@torch.no_grad()
def resolve(agent, obs, log, name):
    course = torch.tensor(log["course_mask"], dtype=torch.bool)
    mask = torch.tensor(log["effective_mask"], dtype=torch.bool)
    if course.shape != (33,) or mask.shape != (33,) or obs["vec"].shape != (67,):
        raise ValueError("expected 67 features and 33 actions")
    index = MACRO_INDEX[name]
    if not bool(course[index] and mask[index]):
        raise ValueError(("illegal controller result", name))
    support = torch.zeros_like(mask)
    support[index] = True
    context = None
    condition = log.get("actual_condition") or log.get("candidate_condition")
    moves = ("forward", "forward_jump", "sprint_jump")
    grid = log.get("grid")
    if (agent.sample_moves and grid and grid[5] in (0,1) and name in moves and
            condition in ("goal:navigation","goal:gathering","goal:hunting","hunting/approach")
            and not log.get("feedback") and not log.get("veto")):
        for a in moves:
            j = MACRO_INDEX[a]
            support[j] = course[j] & mask[j]
        if int(support.sum()) > 1:
            context = history(agent.frames)
    record = Transition(agent.mem.ticks, condition, obs["vec"].copy(), obs["pov"].copy(),
                        course, mask, support, index, index, 0., support.float(), context,
                        agent.mem.decisions)
    dist = distribution(agent.actor, record)
    if record.actor_eligible:
        record.action = int(dist.sample())
        record.old_logp = float(dist.logits[record.action])
    record.probabilities = dist.probs.detach().cpu()
    agent.last_transition = record
    log.update(final_action=record.action, actor_eligible=record.actor_eligible,
               behavior_logp=record.old_logp, proposed=name, support=support.tolist())
    return MACROS[record.action]
