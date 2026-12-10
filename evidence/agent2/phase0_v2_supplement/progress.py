"""Read-only live budget and durable-boundary report; never controls Minecraft."""
import json,time
from collections import Counter
from pathlib import Path
from .record import H,ROOT

def main():
    ledger=json.loads((H/'live_accounting/ledger.json').read_text(encoding='utf8'))
    key,attempt=list(ledger['attempts'].items())[-1]
    folder=ROOT/attempt['folder']; paths=sorted((folder/'boundaries').glob('*.json'))
    rows=[json.loads(p.read_text(encoding='utf8')) for p in paths]
    dispatch=folder/'dispatch.jsonl'
    actions=[json.loads(x) for x in dispatch.read_text(encoding='utf8').splitlines()] if dispatch.exists() else []
    last=rows[-1] if rows else {}
    result=dict(attempt=key,status=attempt['status'],reset_attempts=len(ledger['attempts']),
        charged_macros=ledger['reserved_macros'],wall_seconds=round(time.time()-ledger['started']),
        completed_boundaries=len(rows),latest={k:last.get(k) for k in ('ticks','food','life','meat','wooden_sword','x','y','z')},
        minimum_food=min((x['food'] for x in rows),default=None),
        recent_macros=dict(Counter(x['macro'] for x in actions[-100:])),
        controller_events=[dict(step=x['step'],**e) for x in actions for e in x.get('controller_events',[])][-12:])
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
