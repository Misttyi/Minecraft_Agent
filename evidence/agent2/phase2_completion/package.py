import hashlib,json,subprocess
from pathlib import Path
from .review import main as review
from .export_corrections import main as export
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
    ledger=json.loads((H/'ledger.json').read_text());assert all(a['status'] in ('closed','error') for a in ledger['attempts'])
    review();export()
    prefixes=['evidence/agent2/'+s for s in ('phase2_expert_audit','phase2_expert_repair','phase2_expert_followup','phase2_pickup_retreat')]
    base='187f57fdf6db2493b1f6f7240672cd3afb63602e'
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',base,'--']+prefixes,cwd=ROOT).decode().splitlines()
    b=subprocess.check_output(['git','cat-file','--batch'],cwd=ROOT,input=('\n'.join(base+':'+p for p in paths)+'\n').encode());pos=0
    for p in paths:
        end=b.index(b'\n',pos);size=int(b[pos:end].split()[2]);data=b[end+1:end+1+size];pos=end+size+2
        assert (ROOT/p).read_bytes()==data,p
    frozen=H.with_name('phase2_expert_repair');deps=json.loads((frozen/'runtime_inputs.json').read_text())
    for x in deps:assert sha(frozen/'runtime_snapshot'/x['path'])==x['sha256']
    checks=[]
    for group in ('real','controlled','controlled_student'):
        for f in sorted((H/group).glob('*')):
            if not (f/'receipt.json').exists():continue
            r=json.loads((f/'registration.json').read_text(encoding='utf8'))
            for n,d in r.get('source_hashes',{}).items():
                assert sha(f/'source_snapshot'/n)==d,(str(f),n)
            checks.append(dict(folder=f.relative_to(H).as_posix(),registered_source_hashes=len(r.get('source_hashes',{})),
                note='Early controlled fixtures predate source_hashes; actual source snapshots included in payload.'))
    for p in ['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py']:
        assert (ROOT/p).read_bytes()==subprocess.check_output(['git','show','1f39de9:'+p],cwd=ROOT)
    ticks=sum(a['ticks'] for a in ledger['attempts']);elapsed=max(a['ended'] for a in ledger['attempts'])-ledger['started']
    write(H/'budget_closeout.json',dict(new_starts=ledger['starts'],new_macros=ledger['macros'],new_ticks=ticks,
        batch_elapsed_seconds=elapsed,real_runtime_seconds=sum(a['ended']-a['started'] for a in ledger['attempts']),
        phase2_total_starts=10+ledger['starts'],phase2_total_macros=2910+ledger['macros'],phase2_total_ticks=35552+ticks,
        previous_spend_retained=True,concurrency=1,training_updates=0))
    write(H/'verification.json',dict(status='passed',old_published_files_unchanged=len(paths),
        frozen_dependencies_verified=len(deps),run_sources=checks,alignment='all recorded arrays and masks passed',
        original_expert_and_privileged_unchanged=True))
    files=[dict(path=p.relative_to(H).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(H.rglob('*'))
        if p.is_file() and p.name not in ('delivery_manifest.json','active.lock') and '__pycache__' not in p.parts]
    canonical=''.join(x['path']+'\t'+str(x['bytes'])+'\t'+x['sha256']+'\n' for x in files)
    digest=hashlib.sha256(canonical.encode()).hexdigest()
    write(H/'delivery_manifest.json',dict(payload_sha256=digest,algorithm='SHA256 UTF8 path<TAB>bytes<TAB>sha256<LF>, path sorted',
        files=files,file_count=len(files),payload_bytes=sum(x['bytes'] for x in files),
        excludes=['delivery_manifest.json','active.lock','__pycache__','external handoff']))
    print(json.dumps(dict(payload_sha256=digest,files=len(files))))
if __name__=='__main__':main()
