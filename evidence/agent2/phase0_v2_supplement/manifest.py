"""Canonical supplement payload manifest. Handoff is an external receipt."""
import hashlib,json
from pathlib import Path
from .record import H,ROOT,OUT,put,digest
MANIFEST=OUT/'package_manifest.json'
def payload_files():
 return sorted((p for base in (H,OUT) for p in base.rglob('*') if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts and p.suffix!='.pyc'),key=lambda p:p.relative_to(ROOT).as_posix())
def records():
 return [dict(path=p.relative_to(ROOT).as_posix(),size_bytes=p.stat().st_size,sha256=digest(p)) for p in payload_files()]
def canonical(rows):
 return json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
def build():
 if (H/'live_accounting/active.lock').exists() or (H/'batch_collect.lock').exists():
  raise RuntimeError('final payload manifest requires a closed collection')
 rows=records();sha=hashlib.sha256(canonical(rows)).hexdigest()
 kind='raw_real_supplement_coverage_reported_separately' if (H/'live_accounting/ledger.json').exists() else 'preparation_only_no_real_recordings'
 put(MANIFEST,dict(package_kind=kind,encoding='UTF-8',serialization=dict(sort_keys=True,ensure_ascii=False,separators=[',',':'],allow_nan=False),sort='ascending case-sensitive repo-relative POSIX path (Unicode code-point order)',payload_roots=[H.relative_to(ROOT).as_posix(),OUT.relative_to(ROOT).as_posix()],excluded=['package_manifest.json itself','__pycache__/*.pyc','handoff/agent2_phase0_v2.md (external receipt, not payload)'],incomplete_fragments='Original .tmp fragments are retained and hashed, never treated as complete observations.',files=rows,package_sha256=sha))
 print(json.dumps(dict(files=len(rows),package_sha256=sha)))
 return sha

def verify():
 m=json.loads(MANIFEST.read_text(encoding='utf8'))
 if m['files']!=records():raise ValueError('package file set, bytes or SHA mismatch')
 if hashlib.sha256(canonical(m['files'])).hexdigest()!=m['package_sha256']:raise ValueError('canonical package SHA mismatch')
 print(json.dumps(dict(package_verified=True,files=len(m['files']),package_sha256=m['package_sha256'])))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--build',action='store_true');a=p.parse_args()
 build() if a.build else verify()
