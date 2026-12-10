"""Audit additional chains in existing, uninterrupted selected windows only.

This does not change teacher labels, infer online inputs, or collect new data.
All indices below are boundary OBSERVATIONS; actions are [start, stop).
"""
import csv

from evidence.agent2.phase0.common import ROOT, HERE, OUT, rows, write, replay, dry, gained

CHAIN_NAMES = (
    'collect_process_place_make_tools',
    'resupply_return_original_table_make_tools',
    'air_restored_then_resource',
    'air_restored_dry_then_resource',
)


def first(indices, predicate):
    return next((i for i in indices if predicate(i)), None)


def tool_pair(trace, lo, hi):
    result = {}
    for macro, item in [('craft_sword', 'wooden_sword'), ('craft_pickaxe', 'wooden_pickaxe')]:
        index = first(range(lo, hi + 1), lambda j: trace[j]['macro'] == macro
                      and gained(trace[j - 1], trace[j], item))
        if index is None:
            return None
        result[item] = index
    return result


def detect(trace, start, stop):
    """Return successes and observable attempts; never look outside [start, stop]."""
    chains, attempts = [], []

    def emit(name, begin, end, evidence):
        assert start <= begin < end <= stop
        chains.append(dict(chain=name, start=begin, stop=end,
                           evidence_observations=evidence, status='state_verified_visual_review_required'))

    def resource(j):
        return any(gained(trace[j - 1], trace[j], k) for k in ('log', 'cobblestone', 'coal'))

    placements = [j for j in range(start + 1, stop + 1)
                  if trace[j]['macro'] == 'place_table'
                  and trace[j]['crafting_table'] < trace[j - 1]['crafting_table']]
    for place in placements:
        following_place = next((j for j in placements if j > place), stop + 1)
        end = following_place - 1
        products = tool_pair(trace, place + 1, end)
        gather = first(range(start + 1, place), lambda j: gained(trace[j - 1], trace[j], 'log'))
        process = None if gather is None else first(range(gather + 1, place), lambda j:
            trace[j]['macro'] == 'craft_planks' and gained(trace[j - 1], trace[j], 'planks'))
        made = None if process is None else first(range(process + 1, place), lambda j:
            trace[j]['macro'] == 'craft_table' and gained(trace[j - 1], trace[j], 'crafting_table'))
        full = all(v is not None for v in (gather, process, made, products))
        attempts.append(dict(chain=CHAIN_NAMES[0], observation=place, complete=full,
                             reason='complete' if full else 'missing_ordered_gather_process_table_or_both_tools'))
        if full:
            emit(CHAIN_NAMES[0], gather - 1, max(products.values()),
                 dict(log_pickup=gather, planks=process, table_made=made, table_placed=place, **products))

        # A placed table plus an actual lack of raw material is the attempt trigger.
        # Sword + pickaxe cost five planks and three sticks; each stick recipe
        # costs two planks and yields four sticks. Existing sticks reduce demand.
        needed = 5 + 2 * ((max(0, 3 - int(trace[place]['stick'])) + 3) // 4)
        if not (trace[place].get('table_pos') and trace[place]['planks'] + 4 * trace[place]['log'] < needed
                and trace[place]['wooden_sword'] == 0 and trace[place]['wooden_pickaxe'] == 0):
            continue
        away = first(range(place + 1, end + 1), lambda j: trace[j].get('table_near') == 0)
        pickup = first(range(place + 1, end + 1), lambda j: gained(trace[j - 1], trace[j], 'log'))
        returned = None if away is None or pickup is None else first(range(max(away, pickup) + 1, end + 1), lambda j:
            trace[j].get('table_near') == 1 and trace[j - 1].get('table_near') == 0
            and trace[j]['planks'] >= 5 and trace[j]['stick'] >= 3)
        products = None if returned is None else tool_pair(trace, returned + 1, end)
        finish = None if products is None else max(products.values())
        unchanged = finish is not None and all(trace[j].get('table_pos') == trace[place]['table_pos']
                                               for j in range(place, finish + 1))
        complete = bool(products and unchanged)
        attempts.append(dict(chain=CHAIN_NAMES[1], observation=place, complete=complete,
                             reason='complete' if complete else 'missing_return_tools_or_stable_table_identity'))
        if complete:
            emit(CHAIN_NAMES[1], place - 1, finish,
                 dict(table_placed=place, away=away, log_pickup=pickup, returned=returned,
                      table_position=trace[place]['table_pos'], **products))

    # Each maximal observed low-air run is one respiratory opportunity. A window
    # starting with low air is left-censored: never claim its entry was recorded.
    j = start
    while j < stop:
        if trace[j].get('air', 300) >= 300:
            j += 1
            continue
        low = j
        while j <= stop and trace[j].get('air', 300) < 300:
            j += 1
        restored = j if j <= stop and trace[j].get('air') == 300 else None
        # Do not join a resource after another low-air event to this recovery.
        next_low = stop + 1 if restored is None else next((k for k in range(restored + 1, stop + 1)
                                                       if trace[k].get('air', 300) < 300), stop + 1)
        pickup = None if restored is None else first(range(restored + 1, next_low), resource)
        on_land = None if restored is None else first(range(restored, next_low), lambda k: dry(trace[k]))
        water = first(range(low, (restored or stop) + 1), lambda k: trace[k].get('foot') == 7)
        land_pickup = None if on_land is None else first(range(on_land + 1, next_low), resource)
        evidence = dict(low_air=low, restored=restored, initial_air=trace[low]['air'],
                        entry_observed=low > start and trace[low - 1].get('foot') in (1, 2, 3, 4, 5, 6, 9)
                        and trace[low].get('foot') == 7)
        attempts.append(dict(chain=CHAIN_NAMES[2], observation=low, complete=pickup is not None,
                             reason='complete' if pickup is not None else 'no_resource_before_next_low_air_or_window_end'))
        if pickup is not None:
            emit(CHAIN_NAMES[2], low, pickup, dict(**evidence, resource_pickup=pickup))
        if water is not None:
            complete = on_land is not None and land_pickup is not None
            attempts.append(dict(chain=CHAIN_NAMES[3], observation=low, complete=complete,
                                 reason='complete' if complete else 'no_confirmed_dry_ground_and_later_resource'))
            if complete:
                emit(CHAIN_NAMES[3], low, land_pickup,
                     dict(**evidence, water=water, dry_ground=on_land, resource_pickup=land_pickup))
    return chains, attempts


def main():
    trajectories = {t['trajectory_id']: t for t in rows(OUT / 'trajectories.jsonl')}
    cache, chains, attempts = {}, [], []
    for w in rows(OUT / 'windows.jsonl'):
        t = trajectories[w['trajectory_id']]
        if t['trajectory_id'] not in cache:
            cache[t['trajectory_id']] = replay(ROOT / t['replay_path'])[0]
        found, observed = detect(cache[t['trajectory_id']], w['start'], w['stop'])
        common = dict(trajectory_id=t['trajectory_id'], world_id=t['world_id'], seed=t['seed'],
                      split=t['split'], window_path=w['path'], replay_path=t['replay_path'],
                      replay_sha256=t['replay_sha256'], index_convention='boundary_observations; actions_[start,stop)')
        chains.extend(dict(**common, **c) for c in found)
        attempts.extend(dict(**common, **a) for a in observed)
    write(HERE / 'priority_chains.jsonl', chains)
    write(HERE / 'priority_attempts.jsonl', attempts)
    summary = []
    for name in CHAIN_NAMES:
        for split in ('train', 'validation'):
            cc = [c for c in chains if c['chain'] == name and c['split'] == split]
            aa = [a for a in attempts if a['chain'] == name and a['split'] == split]
            seeds = sorted({c['seed'] for c in cc})
            summary.append(dict(chain=name, split=split, observed_attempts=len(aa),
                                completed_chains=len(cc), incomplete=len(aa)-len(cc),
                                independent_worlds=len(seeds), seeds=' '.join(map(str, seeds)),
                                denominator='observable_triggers_in_selected_windows;not_all_original_attempts'))
    with (HERE / 'priority_coverage.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    for r in summary:
        print(r['chain'], r['split'], f"{r['completed_chains']}/{r['observed_attempts']} chains;",
              r['independent_worlds'], 'worlds;', r['seeds'])


if __name__ == '__main__':
    main()
