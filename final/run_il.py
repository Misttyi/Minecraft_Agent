"""From final/: bash run.sh ../run_il.py dagger14

For CBC1.1 use run_il_recovery.py bc11 to handle expired M1.3 counters.
"""
import subprocess
import sys
from pathlib import Path

from serial import run

if __name__=='__main__':
    if not sys.argv[1:] or not set(sys.argv[1:]) <= {'bc11','dagger14'}:
        raise ValueError('Specify bc11, dagger14 or both')
    subprocess.run([sys.executable,'-B','-m','scripts.evaluate_il','smoke'],
                   cwd=Path(__file__).resolve().parent/'Minecraft_V15',check=True)
    failed=[]
    for name in sys.argv[1:]:
        try:
            run(name+'_native','scripts.evaluate_il',[name])
        except (SystemExit,RuntimeError) as e:
            failed.append((name,str(e)))
    if failed:
        raise RuntimeError(failed)
