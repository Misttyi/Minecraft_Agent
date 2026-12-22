"""Run with bash run.sh ../run_il_recovery.py bc11 from final/."""
import subprocess
import sys
from serial import run, V

if __name__=='__main__':
    name=sys.argv[1]
    assert name in ('bc11','dagger14')
    module='scripts.evaluate_il_recovery'
    subprocess.run([sys.executable,'-B','-m',module,'smoke',name],cwd=V,check=True)
    run(name+'_recovery',module,[name])
