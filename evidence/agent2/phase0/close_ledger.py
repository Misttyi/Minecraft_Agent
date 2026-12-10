"""Close the teacher ledger against persisted full recordings, without starting an environment."""
import json
from evidence.agent2.phase0.common import HERE,OUT,rows,write
from evidence.agent2.phase0.live_events import discover,LIVE


def report():
    ledger=json.loads((LIVE/'ledger.json').read_text())
    events,eps=discover()
    ep_by={e['seed']:e for e in eps}
    attempts=[]
    for row in ledger['attempts'].values():
        seed=row['seed']
        a=dict(row)
        if a['seed']==61301 and a['status']=='failed' and a.get('error','').startswith('PermissionError'):
            a.update(confirmed_macros_dispatched=a['reserved_macros']-1,
                     counting_note='Last precharge did not reach env.step; conservatively reserved and not refunded.')
        else:
            a['confirmed_macros_dispatched']=a['reserved_macros']
        if row['status'] not in ('failed','episode_end','macro_limit'):
            raise RuntimeError('cannot freeze an open campaign')
        if row['status']!='failed':
            e=ep_by[seed]
            assert row['reserved_macros']==e['decisions'] and row['observed_ticks']==e['ticks']
            a.update(replay=e['replay'],replay_sha256=e['replay_sha256'],source_sha256=e['source_sha256'],
                     observed_close_contact_boundaries=e['contact_boundaries'],observed_wet_boundaries=e['foot_water_boundaries'],observed_entries=e['observed_water_entries'],setup_actions=e['setup_actions'])
        obs=[ev for ev in events if ev['seed']==seed]
        a['observed_bouts']={name:dict(attempts=len([ev for ev in obs if ev['chain']==name]),
                        successful=sum(ev['success'] for ev in obs if ev['chain']==name)) for name in ('combat_confirmed_hit','combat_retreat','underwater_air_restored','post_setup_water_exit_to_log','shore_detour_to_log')}
        attempts.append(a)
    write(HERE/'attempts.jsonl',attempts)
    used=sum(r['reserved_macros'] for r in attempts)
    wall=max(r['ended'] for r in attempts)-ledger['start']
    lim=dict(real_start_attempts=16,teacher_macros=12000,wall_seconds=14400,concurrency=1)
    assert len(attempts)<=16 and used<=12000 and wall<=14400
    assert set(ep_by)=={r['seed'] for r in attempts if r['status']!='failed'}
    b=dict(real_start_attempts=len(attempts),real_completed=sum(r['status']=='episode_end' for r in attempts),
           recordings=len(eps),teacher_macros=used,confirmed_macros_dispatched=sum(a['confirmed_macros_dispatched'] for a in attempts),actual_ticks=sum(r['observed_ticks'] for r in attempts),
           collection_wall_seconds=round(wall,2),active_attempt_seconds=round(sum(r['ended']-r['started'] for r in attempts),2),
           student_decisions=0,student_episodes=0,parameter_updates=0,paid_spend=0,limits=lim,
           remaining_starts=16-len(attempts),remaining_macros=12000-used,
           stop_reason='global_macro_cap' if used==12000 else 'start_cap' if len(attempts)==16 else 'allocated_queue_concluded',
           clock_definition='first reservation to final recorded end including idle time; natural end distinct from truncated recording')
    (HERE/'budget.json').write_text(json.dumps(b,indent=2)+'\n',encoding='utf8')
    (HERE/'collection.log').write_text(
       'Historical WSL access failure resolved. Ubuntu-24.04 WSL2, Python 3.8.16, OpenJDK 1.8.0_442, MineRL 0.4.4; existing installation only.\n'
       'Frozen allocations in collection_plan.jsonl. Linux exclusive lock; precharge before reset and macro. Real episodes, one instance at a time.\n'
       'Original teacher on natural starts with local combat corrector, no terrain edits or injected inventory. Diagnostic mock excluded.\n'
       +''.join(f"{a['seed']} {a['split']} {a['task']} {a['status']} macros={a['reserved_macros']} observed_ticks={a['observed_ticks']}\n" for a in attempts)
       +json.dumps(b)+'\n',encoding='utf8')
    return b

if __name__=='__main__': print(report())
