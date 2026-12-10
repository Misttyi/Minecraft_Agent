"""Raw supplement audit; student training-interface admission remains Agent 3's responsibility."""
import json,math
import numpy as np
from pathlib import Path
from .record import H,ROOT,OUT,digest
from .verify import check,lines,validate_record,validate_windows
from mc_rl.privileged import grid_index
from .manager_source.reference import PHASES

def verify_live(root):
    r=json.loads((H/'registration.json').read_text(encoding='utf8'))
    from .runtime import limits_ok
    limits_ok(r['actual_limits'])
    check(r['status']=='confirmed','confirmed actual budget')
    ledger=json.loads((H/'live_accounting/ledger.json').read_text(encoding='utf8'))
    check(not (H/'live_accounting/active.lock').exists(),'collection still active; final audit requires closed recorder')
    check(not (H/'batch_collect.lock').exists(),'batch still active')
    check(ledger['limits']==r['actual_limits'],'registered/ledger budget mismatch')
    check(ledger['registration_sha256']==digest(H/'registration.json'),'registration binding')
    check(len(ledger['attempts'])<=ledger['limits']['reset_attempts'] and ledger['reserved_macros']<=ledger['limits']['teacher_macro_decisions'],'actual budget exceeded')
    if r.get('budget_reduction_reference'):
        reduction=json.loads((ROOT/r['budget_reduction_reference']).read_text(encoding='utf8'))
        before=json.loads((H/'ledger_before_user_budget_reduction.json').read_text(encoding='utf8'))
        check(reduction['status']=='applied_at_closed_world_boundary','budget reduction not applied')
        check(ledger['started']==before['started']==reduction['original_clock'],'original budget clock changed')
        history=next(x for x in ledger['budget_history'] if x['reference']==r['budget_reduction_reference'])
        check(history['before_limits']==before['limits'] and history['after_limits']==reduction['actual_limits'],'reduction history mismatch')
        check(all(ledger['attempts'][k]==v for k,v in before['attempts'].items()),'historical attempts changed after reduction')
        if not r.get('budget_restoration_reference'):
            check(ledger['limits']==reduction['actual_limits'],'owner reduction limits mismatch')
            check(ledger['started']+ledger['limits']['wall_seconds']<=reduction['capture_deadline_epoch'],'capture deadline exceeded by registered cap')
    if r.get('budget_restoration_reference'):
        restored=json.loads((ROOT/r['budget_restoration_reference']).read_text(encoding='utf8'))
        before=json.loads((H/'restoration/baseline/ledger.json').read_text(encoding='utf8'))
        check(restored['status']=='applied_at_closed_world_boundary','restoration not applied')
        check(ledger['limits']==restored['actual_limits'],'restored limits mismatch')
        check(ledger['started']==before['started']==restored['original_clock'],'restoration reset the clock')
        check(all(ledger['attempts'][k]==v for k,v in before['attempts'].items()),'restoration modified completed attempts')
        history=next(x for x in ledger['budget_history'] if x['reference']==r['budget_restoration_reference'])
        check(history['before_limits']==before['limits'] and history['after_limits']==restored['actual_limits'],'restoration history mismatch')
        check(ledger['started']+ledger['limits']['wall_seconds']==restored['capture_deadline_epoch'],'restored deadline mismatch')
        previous_manifest=json.loads((H/'restoration/baseline/package_manifest.json').read_text(encoding='utf8'))
        check(previous_manifest['package_sha256']==restored['baseline_package_sha256'],'baseline package identity')
        records={f['path']:f for f in previous_manifest['files']}
        for old in before['attempts'].values():
            folder=ROOT/old['folder'];prefix=old['folder']+'/'
            check({p.relative_to(ROOT).as_posix() for p in folder.rglob('*') if p.is_file()}=={p for p in records if p.startswith(prefix)},'old raw file census changed')
            for p in [folder/'recording_manifest.json',*folder.rglob('*.tmp')]:
                check(digest(p)==records[p.relative_to(ROOT).as_posix()]['sha256'],'old raw manifest or fragment changed')
    check(sum(a['reserved_macros'] for a in ledger['attempts'].values())==ledger['reserved_macros'],'macro ledger sum')
    if r.get('plan_reallocation_reference'):
        wall=json.loads((ROOT/r['plan_reallocation_reference']).read_text(encoding='utf8'))
        before=json.loads((H/'restoration/ledger_before_wall_reallocation.json').read_text(encoding='utf8'))
        check(wall['status']=='applied_at_closed018' and ledger['limits']==wall['limits_unchanged']==before['limits'],'wall scheduling changed cumulative limits')
        check(ledger['started']==before['started']==wall['original_clock'],'wall scheduling reset original clock')
        check(all(ledger['attempts'][k]==v for k,v in before['attempts'].items()),'wall scheduling modified completed attempts')
    check(all(a.get('ended') is not None for a in ledger['attempts'].values()),'unfinished attempt')
    ordered=sorted(ledger['attempts'].values(),key=lambda a:a['started'])
    for i,a in enumerate(ordered):
        check(a['started']<ledger['started']+ledger['limits']['wall_seconds'],'startup after global wall cap')
        check(a['deadline']<=ledger['started']+ledger['limits']['wall_seconds'],'watchdog beyond global cap')
        if i:check(a['started']>=ordered[i-1]['ended'],'overlapping single-instance attempts')
    plan={p['seed']:p for p in lines(root/'collection_plan.jsonl')}
    episodes=lines(root/'episodes.jsonl');windows=lines(root/'windows.jsonl')
    placements=lines(H/'seal_placement_evidence.jsonl')
    check(len({(r['episode_id'],r['step']) for r in placements})==len(placements),'duplicate seal evidence')
    versions=json.loads((H/'source_versions.json').read_text(encoding='utf8'))
    teachers={x['sha256']:x for x in versions['teachers']}
    check({e['episode_id'] for e in episodes}==set(ledger['attempts']),'episode/attempt census mismatch')
    check(all(r['episode_id'] in ledger['attempts'] for r in placements),'unknown seal evidence episode')
    ann={};seen={};n=0
    for ep in episodes:
        p=plan[ep['seed']];check(ep['split']==p['split'] and ep['world_id']==p['world_id'] and ep['task']==p['task'],'episode plan mismatch')
        check(seen.setdefault(ep['world_id'],ep['split'])==ep['split'],'cross-side world')
        folder=(ROOT/ep['replay']).parent;m=json.loads((folder/'trace.json').read_text(encoding='utf8'))
        teacher_sha=m['source_hashes'][(H/'controller.py').relative_to(ROOT).as_posix()]
        check(teacher_sha in teachers and ep['teacher_source_sha256']==teacher_sha,'teacher source version unknown')
        check(ep['teacher_commit']==teachers[teacher_sha]['commit'],'teacher commit index mismatch')
        check(ep['recorder_commit']==versions['recorder']['commit'],'recorder commit index mismatch')
        check(m['source_hashes'][versions['recorder']['path']]==versions['recorder']['sha256'],'registered recorder changed')
        a=ledger['attempts'][ep['episode_id']]
        check(a['deadline']<=a['started']+p['budget']['proposed_wall_seconds'],'per-world watchdog beyond plan')
        check(a['reserved_macros']<=p['budget']['proposed_macro_decisions'],'per-world macro cap')
        check(a['reserved_macros']>=len(m['actions'])+len(m['pending_dispatch']),'unreserved action')
        check(a['completed_macros']==len(m['actions']),'completed macro count')
        for f in json.loads((folder/'recording_manifest.json').read_text(encoding='utf8'))['files']:
            q=folder/f['path'];check(q.stat().st_size==f['size_bytes'] and digest(q)==f['sha256'],'raw recording SHA')
        for rel,sha in m['source_hashes'].items():check(digest(folder/'source_snapshot'/rel)==sha,'source snapshot SHA')
        if not ep['has_initial_boundary']:
            check(not m['actions'],'action without reset observation');continue
        d,b,m=validate_record(folder);n+=len(d['labels']);ann[ep['source']]=m['actions']
        for action in m['actions']:
            check(action.get('phase_id') in PHASES.get(action.get('skill_id'),()),'unknown shared skill/phase ID')
            check(action.get('eligibility') in ('candidate','teacher_only','uncertain','diagnostic'),'unknown evidence eligibility')
        seal_rows=[r for r in placements if r['episode_id']==ep['episode_id']]
        check({r['step'] for r in seal_rows}=={i for i,a in enumerate(m['actions']) if a['macro']=='seal_above'},'seal evidence census')
        for r in seal_rows:
            pre,post=m['trace'][r['step']:r['step']+2]
            for boundary,suffix in ((pre,'before'),(post,'after')):
                st=boundary['state'];cell=[math.floor(st['x']),math.floor(st['y'])+2,math.floor(st['z'])]
                check(r['top_cell_'+suffix]==cell,'seal top cell mismatch')
                check(r['top_code_'+suffix]==boundary['diagnostic']['priv']['grid'][grid_index(0,2,0)],'seal top grid mismatch')
            for consumption in r['placement_consumptions']:
                pa,pb=ROOT/consumption['before_source'],ROOT/consumption['after_source']
                check(pa.parent==folder/'substeps' and pb.parent==folder/'substeps','placement evidence crossed recording')
                check(digest(pa)==consumption['before_sha256'] and digest(pb)==consumption['after_sha256'],'placement source SHA')
                a0,b0=json.loads(pa.read_text()),json.loads(pb.read_text());material=consumption['material']
                check(pre['ticks']<=a0['info']['survival_steps']<b0['info']['survival_steps']<=post['ticks'],'placement substep crossed macro')
                check(b0['action'].get('place')==material,'placement command mismatch')
                check(a0['raw']['inventory'][material]==consumption['before'] and b0['raw']['inventory'][material]==consumption['after']<consumption['before'],'placement consumption mismatch')
            if r['seal_confirmed']:
                check(bool(r['placement_consumptions']) and r['top_cell_before']==r['top_cell_after'] and r['top_code_before']==1 and r['top_code_after'] not in (None,0,1,7,8),'unconfirmed seal credited')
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
    reviews=[]
    for name in ('manual_chain_reviews.jsonl','manual_meal_reviews.jsonl','manual_event_reviews.jsonl'):
        if (H/name).exists():reviews.extend(lines(H/name))
    for review in reviews:
        check(review['episode_id'] in ledger['attempts'],'unknown reviewed episode')
        folder=root/'raw'/review['episode_id']
        for b in review.get('boundary_hashes',[]):
            stem='%06d'%b['step']
            check(digest(folder/'boundaries'/(stem+'.json'))==b['json_sha256'],'review boundary JSON changed')
            check(digest(folder/'boundaries'/(stem+'.npz'))==b['pov_npz_sha256'],'review POV changed')
    return dict(status='raw_supplement_audit_passed_coverage_separate',real_resets=len(ledger['attempts']),
                charged_macros=ledger['reserved_macros'],completed_actions=n,candidate_windows=len(windows),
                agent3_admission='pending',all_requirements_met=False)
