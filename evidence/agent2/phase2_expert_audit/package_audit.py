"""Canonical content manifest, excluding itself and the external Git receipt."""
import hashlib,json
from .audit_history import H,write

def run():
    rows=[]
    for p in sorted(H.rglob('*'),key=lambda p:p.relative_to(H).as_posix()):
        if not p.is_file() or p.name=='delivery_manifest.json' or '__pycache__' in p.parts:continue
        b=p.read_bytes();rows.append(dict(path=p.relative_to(H).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    encoded=json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
    result=dict(schema='agent2.phase2.audit.v1',files=rows,package_sha256=hashlib.sha256(encoded).hexdigest(),
        canonicalization='SHA256 of UTF8 compact JSON files array; sort_keys=true, ensure_ascii=false; paths case-sensitive POSIX order; exclude this manifest and external handoff receipt.')
    write(H/'delivery_manifest.json',result)
    for r in rows:assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows),package_sha256=result['package_sha256'])))
if __name__=='__main__':run()
