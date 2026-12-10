"""Read-only live budget and durable-boundary report; never controls Minecraft."""
import json,time
from collections import Counter
from pathlib import Path
from .record import H,ROOT
from .analyze import factual_events,hunt_attempts

def main():
    ledger=json.loads((H/'live_accounting/ledger.json').read_text(encoding='utf8'))
    key,attempt=list(ledger['attempts'].items())[-1]
    folder=ROOT/attempt['folder']; paths=sorted((folder/'boundaries').glob('*.json'))
    rows=[json.loads(p.read_text(encoding='utf8')) for p in paths]
    dispatch=folder/'dispatch.jsonl'
    actions=[json.loads(x) for x in dispatch.read_text(encoding='utf8').splitlines()] if dispatch.exists() else []
    last=rows[-1] if rows else {}
    n=min(len(actions),max(0,len(rows)-1))
    partial=dict(trace=rows[:n+1],actions=[dict(a,tick_after=rows[i+1]['ticks']) for i,a in enumerate(actions[:n])],
                 task=attempt['task'],recording_stop='active_partial_not_a_final_export')
    facts=factual_events(partial);hunts=hunt_attempts(partial,facts)
    outcomes=[e for e in facts if e['event'] in ('confirmed_hit','pickup','actual_meal','urgent_food_trigger')]
    result=dict(attempt=key,status=attempt['status'],reset_attempts=len(ledger['attempts']),
        charged_macros=ledger['reserved_macros'],wall_seconds=round(time.time()-ledger['started']),
        completed_boundaries=len(rows),latest={k:last.get('state',{}).get(k,last.get(k)) for k in ('ticks','food','life','air','meat','wooden_sword','x','y','z')},
        minimum_food=min((x['food'] for x in rows),default=None),
        seen_species=sorted({e['species'] for e in facts if e['event']=='teacher_entity_presence'}),
        resources={k:last.get('state',{}).get(k) for k in ('log','planks','wooden_pickaxe','crafting_table','cobblestone','furnace','cooked','hand','sealed')},
        recent_macros=dict(Counter(x['macro'] for x in actions[-100:])),
        factual_outcome_counts=dict(Counter(e['event'] for e in outcomes)),recent_factual_outcomes=outcomes[-6:],
        provisional_complete_chains=[h for h in hunts if h['complete_fact_chain']],
        controller_events=[dict(step=x['step'],**e) for x in actions for e in x.get('controller_events',[])][-12:])
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
