"""Raw supplement audit; student training-interface admission remains Agent 3's responsibility."""
import json
import numpy as np
from pathlib import Path
from .record import H,ROOT,OUT,digest
from .verify import check,lines,validate_record,validate_windows

def verify_live(root):
    r=json.loads((H/'registration.json').read_text(encoding='utf8'))
    check(r['status']=='confirmed' and r['actual_limits']==dict(reset_attempts=24,teacher_macro_decisions=48000,wall_seconds=28800,concurrency=1),'confirmed actual budget')
    ledger=json.loads((H/'live_accounting/ledger.json').read_text(encoding='utf8'))
    check(not (H/'live_accounting/active.lock').exists(),'collection still active; final audit requires closed recorder')
    check(not (H/'batch_collect.lock').exists(),'batch still active')
    check(len(ledger['attempts'])<=24 and ledger['reserved_macros']<=48000,'actual budget exceeded')
    check(sum(a['reserved_macros'] for a in ledger['attempts'].values())==ledger['reserved_macros'],'macro ledger sum')
    check(all(a.get('ended') is not None for a in ledger['attempts'].values()),'unfinished attempt')
    ordered=sorted(ledger['attempts'].values(),key=lambda a:a['started'])
    for i,a in enumerate(ordered):
        check(a['started']<ledger['started']+ledger['limits']['wall_seconds'],'startup after global wall cap')
        check(a['deadline']<=ledger['started']+ledger['limits']['wall_seconds'],'watchdog beyond global cap')
        if i:check(a['started']>=ordered[i-1]['ended'],'overlapping single-instance attempts')
    plan={p['seed']:p for p in lines(root/'collection_plan.jsonl')}
    episodes=lines(root/'episodes.jsonl');windows=lines(root/'windows.jsonl')
    versions=json.loads((H/'source_versions.json').read_text(encoding='utf8'))
    teachers={x['sha256']:x for x in versions['teachers']}
    check({e['episode_id'] for e in episodes}==set(ledger['attempts']),'episode/attempt census mismatch')
    ann={};seen={};n=0
    for ep in episodes:
        p=plan[ep['seed']];check(ep['split']==p['split'] and ep['world_id']==p['world_id'],'episode side mismatch')
        check(seen.setdefault(ep['world_id'],ep['split'])==ep['split'],'cross-side world')
        folder=(ROOT/ep['replay']).parent;m=json.loads((folder/'trace.json').read_text(encoding='utf8'))
        teacher_sha=m['source_hashes'][(H/'controller.py').relative_to(ROOT).as_posix()]
        check(teacher_sha in teachers and ep['teacher_source_sha256']==teacher_sha,'teacher source version unknown')
        check(ep['teacher_commit']==teachers[teacher_sha]['commit'],'teacher commit index mismatch')
        check(ep['recorder_commit']==versions['recorder']['commit'],'recorder commit index mismatch')
        check(m['source_hashes'][versions['recorder']['path']]==versions['recorder']['sha256'],'registered recorder changed')
        a=ledger['attempts'][ep['episode_id']]
        check(a['reserved_macros']<=p['budget']['proposed_macro_decisions'],'per-world macro cap')
        check(a['reserved_macros']>=len(m['actions'])+len(m['pending_dispatch']),'unreserved action')
        check(a['completed_macros']==len(m['actions']),'completed macro count')
        for f in json.loads((folder/'recording_manifest.json').read_text(encoding='utf8'))['files']:
            q=folder/f['path'];check(q.stat().st_size==f['size_bytes'] and digest(q)==f['sha256'],'raw recording SHA')
        for rel,sha in m['source_hashes'].items():check(digest(folder/'source_snapshot'/rel)==sha,'source snapshot SHA')
        if not ep['has_initial_boundary']:
            check(not m['actions'],'action without reset observation');continue
        d,b,m=validate_record(folder);n+=len(d['labels']);ann[ep['source']]=m['actions']
        check(not any(float(x) for x in m['trace'][0]['standard']['inventory'].values()),'nonempty starting inventory')
        for t in m['trace'][1:]:
            check(t['clock']=='survival_steps' and t['base_info']['survival_steps']==t['ticks'],'unmeasured game clock')
        for w in [w for w in windows if w['source']==ep['source']]:
            check(w['world_id']==ep['world_id'] and w['split']==ep['split'],'window source identity')
            check(w['source_sha256']==digest(folder/'actions.npz'),'window source SHA')
            check(digest(ROOT/w['path'])==w['sha256'],'candidate SHA')
            with np.load(ROOT/w['path'],allow_pickle=False) as candidate:
                check(set(candidate.files)==set(d),'candidate four keys')
                for key in d:check(np.array_equal(candidate[key],d[key][w['start']:w['stop']]),'candidate raw-row offset')
    validate_windows(windows,ann)
    for side in ('train','validation'):
        expected=sorted({w['path'] for w in windows if w['split']==side})
        check((root/(side+'.txt')).read_text(encoding='utf8').splitlines()==expected,'candidate file list mismatch')
    for review in lines(H/'manual_chain_reviews.jsonl') if (H/'manual_chain_reviews.jsonl').exists() else []:
        folder=root/'raw'/review['episode_id']
        for b in review.get('boundary_hashes',[]):
            stem='%06d'%b['step']
            check(digest(folder/'boundaries'/(stem+'.json'))==b['json_sha256'],'review boundary JSON changed')
            check(digest(folder/'boundaries'/(stem+'.npz'))==b['pov_npz_sha256'],'review POV changed')
    return dict(status='raw_supplement_audit_passed_coverage_separate',real_resets=len(ledger['attempts']),
                charged_macros=ledger['reserved_macros'],completed_actions=n,candidate_windows=len(windows),
                agent3_admission='pending',all_requirements_met=False)
