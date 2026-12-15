"""Frozen survival policy with supervised Mock food-collection and meal heads."""

import torch
from torch import nn

from mc_rl.features import (
    APPENDED_MEAT_ITEMS, EXTRA_NAMES, MEAT_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES,
    core_vector_size, vector_size,
)
from mc_rl.macros import MACRO_INDEX
from mc_rl.models import ActorCritic, NEG_INF
from mc_rl.tasks import TASK_INDEX, TASKS


FIELDS = {name: i for i, (name, _) in enumerate(VECTOR_NAMES)}
TASK_OFFSET = core_vector_size() - len(TASKS)
HOME_OFFSET = core_vector_size() + EXTRA_NAMES.index("home_sin")
INVENTORY_OFFSET = len(VECTOR_NAMES) + 2
MEAT_FIELDS = [INVENTORY_OFFSET + i for i, name in enumerate(VECTOR_INVENTORY_ITEMS) if name in MEAT_ITEMS]
MEAT_FIELDS += list(range(vector_size() - len(APPENDED_MEAT_ITEMS), vector_size()))

HUNT_ACTIONS = tuple(MACRO_INDEX[name] for name in (
    "forward", "turn_left", "turn_right", "turn_left_big", "turn_right_big", "look_level", "attack", "equip_sword",
))
MEAL_ACTIONS = tuple(MACRO_INDEX[name] for name in ("sneak", "equip_meat", "eat"))


def hunt_features(obs):
    """Encode animal silhouettes from the standard Mock POV and the current pose."""
    vec, pov = obs["vec"], obs["pov"]
    red, green, blue = pov.unbind(-1)
    pig = (red == 240) & (green == 160) & (blue == 150)
    other = (red == 60) & (green == 40) & (blue == 30)
    columns = (pig | other).any(dim=1)
    empty = torch.zeros_like(columns[:, :1])
    start = columns & ~torch.cat((empty, columns[:, :-1]), dim=1)
    end = columns & ~torch.cat((columns[:, 1:], empty), dim=1)
    x = torch.arange(pov.shape[2], device=pov.device)
    left = torch.where(start, x, -1).cummax(dim=1).values
    width = torch.where(end, x - left + 1, 0)
    center = (x + left + 1).float() / 2
    frame_center = pov.shape[2] / 2
    normalized = (center - frame_center) / frame_center
    target = (width - normalized.abs() / 2).argmax(dim=1, keepdim=True)
    width = width.gather(1, target).float()
    visible = width > 0
    offset = normalized.gather(1, target).masked_fill(~visible, 0)
    position = vec[:, [FIELDS["pitch"], FIELDS["dist"], FIELDS["stuck"], HOME_OFFSET, HOME_OFFSET + 1]]
    return torch.cat((offset, width / 12, position, obs["mask"][:, MACRO_INDEX["equip_sword"], None]), dim=1)


def meal_features(obs):
    vec = obs["vec"]
    state = vec[:, [FIELDS["food"], FIELDS["saturation"], FIELDS["ticks"]]]
    is_eat = vec[:, TASK_OFFSET + TASK_INDEX["eat"], None]
    return torch.cat((state, is_eat, obs["mask"][:, list(MEAL_ACTIONS[1:])]), dim=1)


class FoodPolicy(ActorCritic):
    """Retain the original network's exact decisions outside the targeted states."""

    def __init__(self, vec_dim, num_actions, arch="mock_food", hidden=640, vec_hidden=320, pov_size=64):
        super().__init__(vec_dim, num_actions, arch="cnn", hidden=hidden, vec_hidden=vec_hidden, pov_size=pov_size)
        self.arch = arch
        self.requires_grad_(False)
        self.hunter = nn.Sequential(nn.Linear(8, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(),
                                    nn.Linear(48, len(HUNT_ACTIONS)))
        self.meals = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                   nn.Linear(32, len(MEAL_ACTIONS)))

    def base_forward(self, obs):
        return super().forward(obs)

    def forward(self, obs):
        vec = obs["vec"]
        hunt = vec[:, TASK_OFFSET + TASK_INDEX["hunt"]] > 0.5
        eat = vec[:, TASK_OFFSET + TASK_INDEX["eat"]] > 0.5
        day = vec[:, TASK_OFFSET + TASK_INDEX["survive_day"]] > 0.5
        sheltered = (vec[:, FIELDS["sealed"]] > 0) & (vec[:, FIELDS["sky"]] < 0.5)
        stock = (vec[:, MEAT_FIELDS] > 0).any(dim=1)
        meal = stock & (eat | (day & sheltered))
        hunt = hunt | (eat & ~stock)

        logits, value = self.base_forward(obs)
        for selected, features, head, actions in (
            (hunt, hunt_features, self.hunter, HUNT_ACTIONS),
            (meal, meal_features, self.meals, MEAL_ACTIONS),
        ):
            if selected.any():
                batch = {key: item[selected] for key, item in obs.items()}
                allowed = batch["mask"][:, list(actions)]
                scores = head(features(batch)).masked_fill(~allowed, NEG_INF)
                restricted = logits[selected].new_full((scores.shape[0], logits.shape[1]), NEG_INF)
                restricted[:, list(actions)] = scores
                logits[selected] = restricted
        return logits, value
