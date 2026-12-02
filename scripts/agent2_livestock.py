"""Interpret the original MineRL nearby-entity packet for the training teacher."""

import numpy as np

from mc_rl.privileged import MEAT_DROPS, _build_handlers, set_world_seed


def read_entities(info):
    """Keep the entity name for mobs and use the item stack type for dropped meat."""
    entities = []
    livestock = {}
    origin = [
        info.get(k, info.get(f)) for k, f in (("XPos", "xpos"), ("YPos", "ypos"), ("ZPos", "zpos"))
    ]
    for entity in info.get("priv_entities") or []:
        kind = str(entity.get("type", "")).split(":")[-1]
        if entity.get("quantity", 0) > 0 and kind in MEAT_DROPS:
            entity = dict(entity, name=kind)
        entities.append(entity)
        if entity.get("name") not in ("Cow", "Pig") or any(v is None for v in origin):
            continue
        coords = tuple(float(np.float32(entity[k] - p)) for k, p in zip(("x", "y", "z"), origin))
        if entity.get("id") and entity.get("life") is not None:
            livestock[(entity["name"], *coords)] = (str(entity["id"]), float(entity["life"]))
    return dict(info, priv_entities=entities), livestock


def visible_hit(info):
    sight = info.get("LineOfSight") or {}
    if sight.get("hitType") not in ("block", "entity", "item") or any(
        k not in sight for k in ("x", "y", "z", "distance", "type")
    ):
        return None
    distance = float(sight["distance"])
    if not 4 < distance <= 50:
        return None
    return (str(sight["type"]), float(sight["x"]), float(sight["y"]), float(sight["z"]), distance)


def make_livestock_factory(packet, view_buffer=None):
    """Reuse the assignment world, three sensors, radius, entity cap and action repeat."""
    from survive_day.constants import MAX_EPISODE_STEPS
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper

    grid, base_table, ray = _build_handlers()

    class ItemAwareTable(base_table):
        def from_hero(self, info):
            if view_buffer is not None:
                hit = visible_hit(info)
                if hit:
                    view_buffer.append(hit)
            corrected, metadata = read_entities(info)
            packet.clear()
            packet.update(metadata)
            return super().from_hero(corrected)

    class ForagingSpec(SurviveDayEnvSpec):
        def create_observables(self):
            return super().create_observables() + [grid(), ItemAwareTable(), ray()]

    def factory(seed):
        env = SurviveDayWrapper(
            ForagingSpec(world_seed=seed).make(),
            action_repeat=8,
            strip_reward=False,
            max_episode_steps=MAX_EPISODE_STEPS,
        )
        env.set_seed = lambda new_seed: set_world_seed(env, new_seed)
        return env

    return factory
