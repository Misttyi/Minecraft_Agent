"""Close a live representative window through its owned supervisor; never reset/refund."""
import argparse,json,subprocess,time
from datetime import datetime,timezone,timedelta
from .record import H,ROOT
from .runtime import read
from .live_io import write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--episode',required=True);p.add_argument('--reason',required=True);a=p.parse_args()
 ledger=read(H/'live_accounting/ledger.json');attempt=ledger['attempts'][a.episode]
 if attempt.get('ended') is not None:raise RuntimeError('already closed')
 folder=ROOT/attempt['folder']
 if (folder/'worker_result.json').exists():raise RuntimeError('worker already ending; do not interrupt finalization')
 paths=sorted((folder/'boundaries').glob('*.json'));last=read(paths[-1])
 if last['state']['life']<=0:raise RuntimeError('terminal observation; allow natural finalization')
 decision=H/(a.episode+'_window_close.json')
 if decision.exists():raise RuntimeError('close already requested')
 write_json(decision,dict(date=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S Asia/Shanghai'),episode_id=a.episode,reason=a.reason,
  last_boundary=paths[-1].name,tick=last['ticks'],food=last['state']['food'],life=last['state']['life'],
  reset_attempts=len(ledger['attempts']),charged_macros=ledger['reserved_macros'],elapsed_seconds=time.time()-ledger['started'],
  outcome='window-close requested; final runtime metadata remains authoritative',student_updates=0))
 script="""import os,json,signal
from pathlib import Path
root=Path('/mnt/c/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent')
ledger=json.loads((root/'evidence/agent2/phase0_v2_supplement/live_accounting/ledger.json').read_text())
episode=__EPISODE__
folder=root/ledger['attempts'][episode]['folder']
assert not (folder/'worker_result.json').exists(),'worker already ending'
pid=json.loads((root/'evidence/agent2/phase0_v2_supplement/live_accounting/active.lock').read_text())['pid']
assert b'batch_collect' in (Path('/proc')/str(pid)/'cmdline').read_bytes()
children=[p for p in Path('/proc').glob('[0-9]*') if (p/'cmdline').exists() and b'--worker' in (p/'cmdline').read_bytes() and str(folder).encode() in (p/'cmdline').read_bytes()]
assert len(children)==1,'expected one owned live worker'
assert 'PPid:\\t'+str(pid)+'\\n' in (children[0]/'status').read_text()
assert not (folder/'worker_result.json').exists(),'worker now ending'
os.kill(pid,signal.SIGINT)
print('Window close requested for',episode,'via owned supervisor',pid)
""".replace('__EPISODE__',repr(a.episode))
 subprocess.run(['wsl','-d','Ubuntu-24.04','--','/home/weixi/.local/share/mc-lwy/py38/bin/python','-B','-c',script],check=True)
if __name__=='__main__':main()
