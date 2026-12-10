"""Run required commands and four failing counterexamples, preserving stdout/stderr."""
import subprocess
import sys
from evidence.agent2.phase0.common import ROOT,HERE,OUT,rows,write,sha

def main():
    commands=[(['-m','evidence.agent2.dagger01.verify'],0,None),
              (['-m','evidence.agent2.phase0.build','--root','runs/demo/phase0_v1'],0,None),
              (['-m','evidence.agent2.phase0.verify','--root','runs/demo/phase0_v1'],0,None)]
    for name,expected in [('duplicate','duplicate source interval'),('leak','leaked forbidden seed'),('mask','illegal label under pre-mask'),('offset','post-state offset')]:
        commands.append((['-m','evidence.agent2.phase0.verify','--negative',name,'--skip-loader'],1,expected))
    commands.extend([
        (['-m','evidence.agent2.phase0.live_events'],0,None),
        (['-m','evidence.agent2.phase0.recovery_events'],0,None),
        (['-m','evidence.agent2.phase0.shore'],0,None),
        (['-m','evidence.agent2.phase0.audit'],0,None),
        (['-m','unittest','evidence.agent2.phase0.test_contacts','-v'],0,'OK'),
        (['-m','evidence.agent2.phase0.priority_audit'],0,None),
        (['-m','unittest','evidence.agent2.phase0.test_priority_audit','-v'],0,'OK'),
        (['-m','evidence.agent2.phase0.priority_review'],0,None),
        (['-m','evidence.agent2.phase0.review_live'],0,None),
    ])
    results=[]
    with (HERE/'validation.log').open('w',encoding='utf-8') as log:
        for args,expected,message in commands:
            p=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            log.write('$ python '+' '.join(args)+'\n'+p.stdout+f'\nexit_code={p.returncode}\n\n');log.flush()
            ok=p.returncode==expected and (message is None or message in p.stdout)
            results.append(dict(command='python '+' '.join(args),exit_code=p.returncode,expected_exit_code=expected,passed=ok))
            print(results[-1],flush=True)
            if not ok: raise SystemExit(1)
    write(HERE/'validation_results.jsonl',results)

if __name__=='__main__':main()
