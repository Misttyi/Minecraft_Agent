import json
import sys
import time
from evidence.agent2.phase0.common import OUT, HERE, rows
from evidence.agent2.phase0.live_events import discover, LIVE

def main(seed,bank=False):
    ledger=json.loads((LIVE/'ledger.json').read_text())
    attempts=ledger['attempts']
    if str(seed) in attempts: return 3
    if (sum(a['reserved_macros'] for a in attempts.values())>=12000 or len(attempts)>=16
            or time.time()-ledger['start']>=14400): return 4
    def closed(a):
        return a['status'] in ('episode_end','macro_limit') or (a['seed']==61301 and a['status']=='failed'
                   and a.get('error','').startswith('PermissionError') and a.get('ended') and a['reserved_macros']==24)
    if any(not closed(a) for a in attempts.values()):
        raise RuntimeError('incomplete launch: inspect before continuing')
    p=next(r for r in rows(OUT/'collection_plan.jsonl') if r['seed']==seed and r['source']=='phase0_live')
    if p['status'].startswith('deferred_'):return 3
    is_bank='bank_collect' in p['command']
    if is_bank != bank: return 3
    events,_=discover()
    names=('combat_confirmed_hit','combat_retreat') if p['task']=='combat' else ('land_enter_water_exit_to_resource','recovery_unstick_to_resource')
    if 'hunt_collect' in p['command']:names=('new_hunt_from_initial_search',)
    if p['task']=='survive_day':
        names=('shore_detour_to_log',) if bank else ('post_setup_water_exit_to_log',)
        events.extend(dict(**r,success=True) for r in rows(HERE/'shore_cases.jsonl') if r['chain'] in names)
    quota=1 if p['split']=='validation' else 2
    if all(len({r['seed'] for r in events if r['success'] and r['chain']==name and r['split']==p['split']})>=quota for name in names):
        return 3
    return 0

if __name__=='__main__':
    sys.exit(main(int(sys.argv[1]),'--bank' in sys.argv[2:]))
