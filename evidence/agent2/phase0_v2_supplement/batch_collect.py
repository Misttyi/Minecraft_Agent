"""Sequential runner over the registered plan. Never changes registered runtime or budgets."""
import json,time,threading,subprocess
from pathlib import Path
from .runtime import supervise,authorize,read,remaining,Lock
from .record import H,OUT,ROOT
from .verify import validate_record
from .analyze import main as analyze
from .render_windows import main as render_windows

def postprocess(folder=None):
    # Existing host Python avoids slow repeated drvfs reads after Minecraft has closed.
    # This only verifies/derives exports; real runtime and accounting remain in WSL.
    host_python=Path('/mnt/c/Users/weixi/anaconda3/python.exe')
    if host_python.is_file():
        root=subprocess.check_output(['wslpath','-w',str(ROOT)],text=True).strip()
        script='import os;os.chdir('+repr(root)+');from pathlib import Path;'
        if folder is not None:
            rel=folder.relative_to(ROOT).as_posix()
            script+='from evidence.agent2.phase0_v2_supplement.verify import validate_record;validate_record(Path('+repr(rel)+'));'
        script+='from evidence.agent2.phase0_v2_supplement.analyze import main as analyze;from evidence.agent2.phase0_v2_supplement.render_windows import main as render;analyze();render()'
        subprocess.run([str(host_python),'-B','-c',script],check=True)
    else:
        if folder is not None:validate_record(folder)
        analyze();render_windows()

def main():
    authorize()
    finished=threading.Event()
    def report():
        while not finished.wait(45):
            try:
                p=H/'live_accounting/ledger.json'
                if not p.exists():continue
                l=read(p);last=list(l['attempts'].items())[-1]
                print(json.dumps(dict(progress=True,attempts=len(l['attempts']),macros=l['reserved_macros'],
                    wall_seconds=round(time.time()-l['started']),current=last[0],status=last[1]['status'])),flush=True)
            except Exception as e:print('monitor_read_retry: '+repr(e),flush=True)
    monitor=threading.Thread(target=report,daemon=True);monitor.start()
    try:
        with Lock(H/'batch_collect.lock'):
            # A manually started first attempt is allowed to finish; no concurrent Minecraft instance.
            while (H/'live_accounting/active.lock').exists():time.sleep(2)
            if not read(H/'registration.json').get('budget_restoration_reference'):
                postprocess()
            plan=[json.loads(s) for s in (OUT/'collection_plan.jsonl').read_text(encoding='utf8').splitlines()]
            selected=read(H/'registration.json').get('remaining_seed_order')
            if selected:
                by_seed={p['seed']:p for p in plan}
                plan=[by_seed[seed] for seed in selected]
            for p in plan:
                ledger=read(H/'live_accounting/ledger.json')
                if len(ledger['attempts'])>=ledger['limits']['reset_attempts'] or remaining(ledger)<=0 or ledger['reserved_macros']>=ledger['limits']['teacher_macro_decisions']:break
                if any(a['seed']==p['seed'] for a in ledger['attempts'].values()):continue
                selected=read(H/'registration.json').get('remaining_seed_order')
                if selected is not None and p['seed'] not in selected:continue
                # Do not repeatedly spend resets on a broken environment/recorder.
                if any(a.get('status') in ('error','worker_failed') for a in ledger['attempts'].values()):
                    print('STOP: review failed attempt before another reset',flush=True);break
                row=supervise('minerl',p['seed'])
                folder=OUT/'raw'/row['folder'].split('/')[-1]
                m=read(folder/'trace.json')
                postprocess(folder if m['has_initial_boundary'] else None)
                if row['status'] in ('error','worker_failed'):break
            print('BATCH_FINISHED',flush=True)
    finally:finished.set()
if __name__=='__main__':main()
