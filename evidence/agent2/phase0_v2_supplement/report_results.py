"""Final coverage gaps and interrupted-substep reconciliation, without editing raw data."""
import json
from collections import Counter
from .record import H,OUT,ROOT,digest
from .analyze import read,dump_rows,SPECIES
from .live_io import write_json
from mc_rl.features import MEAT_ITEMS

def lines(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()] if p.exists() else []

def main():
    ledger=read(H/'live_accounting/ledger.json')
    if (H/'live_accounting/active.lock').exists() or (H/'batch_collect.lock').exists():
        raise RuntimeError('Final reporting requires a closed collection')
    from .placement_evidence import main as reconcile_placements
    reconcile_placements()
    episodes=lines(OUT/'episodes.jsonl');events=lines(H/'events.jsonl')
    hunts=lines(H/'hunt_attempts.jsonl');meals=lines(H/'meal_chains.jsonl')
    reviews=lines(H/'manual_chain_reviews.jsonl')
    seals=lines(H/'seal_placement_evidence.jsonl');episode_side={e['episode_id']:e['split'] for e in episodes}
    accepted={(r['episode_id'],r['start'],r['stop']) for r in reviews if r.get('complete_chain_confirmed') is True}
    complete={s:len({h['world_id'] for h in hunts if h['split']==s and h['low_food_survive_day']
                    and h['complete_fact_chain'] and (h['episode_id'],h['start'],h['stop']) in accepted}) for s in ('train','validation')}
    reconciled=[];fragments=[]
    for ep in episodes:
        folder=(ROOT/ep['replay']).parent
        returned=[]
        for p in sorted((folder/'substeps').glob('*.json')):
            r=read(p);returned.append((p,r['info'].get('survival_steps')))
        known=max((t for _,t in returned if t is not None),default=0)
        reconciled.append(dict(episode_id=ep['episode_id'],last_complete_macro_tick=ep.get('last_tick',0),
            last_returned_substep_tick=known,additional_observed_ticks=max(0,known-ep.get('last_tick',0)),
            pending_dispatch=ep['pending_dispatch'],unreturned_physical_steps='unknown; no estimate added'))
        for p in sorted(folder.rglob('*.tmp')):
            fragments.append(dict(path=p.relative_to(ROOT).as_posix(),size_bytes=p.stat().st_size,
                sha256=digest(p),status='incomplete_original_fragment_not_a_boundary'))
    species=[]
    for animal,meat in SPECIES.items():
        for side in ('train','validation'):
            es=[e for e in events if e['split']==side and e.get('species')==animal]
            species.append(dict(species=animal,meat=meat,split=side,
                reset_denominator=sum(e['split']==side for e in episodes),
                teacher_detected_worlds=len({e['world_id'] for e in es if e['event']=='teacher_entity_presence'}),
                visually_confirmed_worlds='see explicit manual reviews; teacher detections are not visibility',
                aim_worlds=len({e['world_id'] for e in es if e['event']=='aim'}),
                hit_worlds=len({e['world_id'] for e in es if e['event']=='confirmed_hit'}),
                pickup_worlds=len({e['world_id'] for e in es if e['event']=='pickup'}),
                event_counts=dict(Counter(e['event'] for e in es))))
    missing_meals=[dict(meat=m,split=s) for m in MEAT_ITEMS for s in ('train','validation')
                   if not any(c['meat']==m and c['split']==s for c in meals)]
    shelter={s:dict(attempts=sum(e['event']=='dig_or_seal' and e['split']==s for e in events),
        worlds=len({e['world_id'] for e in events if e['event']=='dig_or_seal' and e['split']==s}),
        confirmed_seal_worlds=len({e['episode_id'] for e in seals if episode_side[e['episode_id']]==s and e['seal_confirmed']}),
        placement_evidence='evidence/agent2/phase0_v2_supplement/seal_placement_evidence.jsonl') for s in ('train','validation')}
    last_ended=max(a['ended'] for a in ledger['attempts'].values())
    budget=dict(reset_attempts=len(ledger['attempts']),charged_macros=ledger['reserved_macros'],
        completed_macros=sum(e['completed_actions'] for e in episodes),
        pending_dispatch=sum(e['pending_dispatch'] for e in episodes),
        elapsed_through_last_finalization_seconds=last_ended-ledger['started'],
        global_first_start_epoch=ledger['started'],limits=ledger['limits'],
        remaining_resets=ledger['limits']['reset_attempts']-len(ledger['attempts']),
        remaining_macros=ledger['limits']['teacher_macro_decisions']-ledger['reserved_macros'],
        remaining_wall_at_last_finalization=max(0,ledger['limits']['wall_seconds']-(last_ended-ledger['started'])),
        student_decisions=0,parameter_updates=0)
    report=dict(status='raw_collection_closed_coverage_review_separate',budget=budget,
        denominators=dict(real_resets=len(episodes),by_task=dict(Counter(e['task'] for e in episodes)),
                          by_split=dict(Counter(e['split'] for e in episodes))),
        low_food_complete_worlds=complete,low_food_targets=dict(train=2,validation=1),
        interrupted_resumed_reviews=[dict(episode_id=r['episode_id'],start=r['start'],stop=r['stop'],
            species=r.get('species'),counted_toward_complete_target=False,
            review_source='evidence/agent2/phase0_v2_supplement/manual_chain_reviews.jsonl')
            for r in reviews if r.get('complete_chain_confirmed') is False and r.get('review_failure')!='visual_track_unconfirmed'],
        unaccepted_visual_track_reviews=[dict(episode_id=r['episode_id'],start=r['start'],stop=r['stop'],
            species=r.get('species'),reason=r['review_failure'],factual_hit_pickup_retained=True,
            counted_toward_complete_target=False,review_source='evidence/agent2/phase0_v2_supplement/manual_chain_reviews.jsonl')
            for r in reviews if r.get('review_failure')=='visual_track_unconfirmed'],
        low_food_hunt_attempts=sum(h['low_food_survive_day'] for h in hunts),
        provisional_fact_chains=sum(h['low_food_survive_day'] and h['complete_fact_chain'] for h in hunts),
        food_le5_triggers=[e for e in events if e['event']=='urgent_food_trigger'],
        tick_bins=read(H/'live_summary.json')['observed_game_ticks_by_bin'],new_dig_seal=shelter,
        species=species,missing_meat_side_combinations=missing_meals,
        meat_types_without_any_equip_eat_chain=[m for m in MEAT_ITEMS if not any(c['meat']==m for c in meals)],
        coverage_minimum_targets_met=(complete['train']>=2 and complete['validation']>=1
            and all(any(c['meat']==m for c in meals) for m in MEAT_ITEMS)
            and all(any(x['species']==animal and x['hit_worlds']>=1 and x['pickup_worlds']>=1 for x in species) for animal in SPECIES)),
        target_interpretation='Minimum:2train+1validation full low-food worlds, each meat at least one real equip/eat chain, each species factual hit/pickup. Both-side meat/species and shelter coverage remain separately reported aspirations; Agent3 admission is separate.',
        coverage_all_targets_met=(complete['train']>=2 and complete['validation']>=1 and not missing_meals
            and all(x['hit_worlds']>=1 and x['pickup_worlds']>=1 for x in species)
            and all(x['worlds']>=1 for x in shelter.values())),agent3_admission='pending',
        warning='Factual intent/hit/pickup chains require continuous POV review before complete-chain acceptance.')
    write_json(H/'gaps.json',report)
    dump_rows(H/'substep_reconciliation.jsonl',reconciled);dump_rows(H/'incomplete_fragments.jsonl',fragments)
    print(json.dumps(dict(budget=budget,reviewed_low_food_complete_worlds=complete,
        missing_meat_side_combinations=len(missing_meals),fragments=len(fragments)),ensure_ascii=False))
if __name__=='__main__':main()
