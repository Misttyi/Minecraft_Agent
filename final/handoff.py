"""Local, evidence-only handoff to the two document owners."""
from integrate import ROOT, V, RESULT, sha
from zipfile import ZipFile, ZIP_DEFLATED

paths=[V/'handoff/agent1.md',V/'handoff/agent4.md',*RESULT.glob('*.json'),*RESULT.glob('replay/*.html')]
paths.extend(p for p in (V/'evidence/agent1').rglob('*') if p.is_file() and p.suffix!='.npz')
paths.extend(p for p in (V/'evidence/agent4/v15').rglob('*') if p.is_file() and p.name!='replay.html')
paths.extend(p for p in (V/'runs/dapg/d14_fixed87/main').iterdir() if p.suffix in ('.json','.jsonl'))
dest=ROOT/'agent1_for_3_4.zip'
with ZipFile(dest,'w',ZIP_DEFLATED) as z:
    for p in sorted(paths):
        z.write(p,p.relative_to(V).as_posix())
with ZipFile(dest) as z:
    assert z.testzip() is None
    assert z.read('results/policy.json')==(RESULT/'policy.json').read_bytes()
print(dest,len(paths),sha(dest))
