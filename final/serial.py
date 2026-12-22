"""Supervise one unmodified course evaluation at a time on the 8 GiB WSL host."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V = ROOT/'Minecraft_V15'

def reap_watchers(worker):
    # The 0.4.4 launcher can stay in Z state until the evaluator exits. Its
    # watcher keeps importing torch for the entire run (~390 MB per world).
    for p in Path('/proc').glob('[0-9]*'):
        try:
            fields=(p/'cmdline').read_bytes().decode().split('\0')
            if fields[1:4] != ['-m','minerl.utils.process_watcher',str(worker.pid)]:
                continue
            launcher=Path('/proc')/str(int(fields[4]))
            if (launcher/'stat').read_text().split()[1:4]!=['(launchClient.sh)','Z',str(worker.pid)]:
                continue
            if worker.poll() is None and (p/'cmdline').read_bytes().decode().split('\0')==fields:
                print(time.ctime(),'retiring watcher for exited game',p.name,launcher.name,flush=True)
                os.kill(int(p.name),signal.SIGTERM)
        except (OSError,IndexError,ValueError):
            continue

def run(name,module,args):
    work=ROOT/'native'/name
    work.mkdir(exist_ok=False,parents=True)
    env = dict(os.environ, PYTHONPATH=str(V), PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',LIBGL_ALWAYS_SOFTWARE='1',
               _JAVA_OPTIONS='-Xmx1024m -XX:ActiveProcessorCount=4 -XX:+UseSerialGC')
    java=Path.home()/'miniconda3/envs/mc'
    env['JAVA_HOME']=str(java)
    env['PATH']=str(java/'bin')+':'+str(Path.home()/'mc_real_v120/x11-tools/usr/bin')+':'+env['PATH']
    print(time.ctime(),'start',name,flush=True)
    with (work/'run.log').open('w') as log:
        worker=subprocess.Popen([str(java/'bin/python'),'-B','-m',module]+args,
                    cwd=work,stdout=log,stderr=subprocess.STDOUT,env=env)
        while worker.poll() is None:
            reap_watchers(worker)
            time.sleep(8)
    print(time.ctime(),'exit',name,worker.returncode,flush=True)
    if worker.returncode:
        raise SystemExit(worker.returncode)
    if 'Connection reset by peer' in (work/'run.log').read_text(errors='replace'):
        raise RuntimeError('Infrastructure failure, retain diagnostics and repeat the complete run')

if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='policy':
            run(name,'scripts.evaluate_v15',['--out','results/policy.json'])
        elif name=='control':
            run(name,'scripts.v15_control',[])
        else:
            raise ValueError(name)
