"""Freeze and verify a local candidate's exact files; does not publish/sign off.

Package identity = SHA256(canonical JSON of sorted path/size/sha256 records).
The manifest itself is excluded to avoid a circular hash.
"""
import argparse
import hashlib
import json
from pathlib import Path

from evidence.agent2.phase0.common import ROOT, HERE, OUT, SCHEMA, rows, rel

MANIFEST = HERE / 'package_manifest.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def package_paths():
    files = {ROOT / 'handoff/agent2_phase0.md'}
    for folder in (OUT, HERE):
        files.update(p for p in folder.rglob('*') if p.is_file()
                     and p != OUT/'raw/recovery_v4_e9efdf0.zip' and p.name != 'run.lock'
                     and '__pycache__' not in p.parts and p.suffix != '.pyc' and p != MANIFEST)
    for t in rows(OUT / 'trajectories.jsonl'):
        files.update(ROOT / t[k] for k in ('source_path', 'replay_path'))
    # Freeze the actual production loader, preprocessing, teacher, task and replay
    # helpers used to interpret this package, without changing shared source files.
    for folder in ('mc_rl', 'survive_day'):
        files.update((ROOT / folder).rglob('*.py'))
    files.update((ROOT / 'evidence/agent2/dagger01').glob('*.py'))
    return sorted(files, key=rel)


def identity(records):
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def create():
    records = [dict(path=rel(p), size_bytes=p.stat().st_size, sha256=digest(p)) for p in package_paths()]
    package = dict(schema_version=SCHEMA, status='blocked', cross_signoff='pending_agent3',
                   hash_algorithm='SHA-256', identity_encoding='UTF-8 canonical JSON: sort_keys, separators=(comma,colon), ensure_ascii=false',
                   package_sha256=identity(records), files=records,
                   note='Local snapshot, not proof of semantic correctness or Agent 3 receipt. Historical dependencies are included by exact path and hash.')
    MANIFEST.write_text(json.dumps(package, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return package


def verify(package=None):
    if package is None:
        package = json.loads(MANIFEST.read_text(encoding='utf-8'))
    records = package['files']
    if package['package_sha256'] != identity(records):
        raise ValueError('manifest aggregate identity mismatch')
    expected = [rel(p) for p in package_paths()]
    if [r['path'] for r in records] != expected:
        raise ValueError('manifest file set mismatch')
    for r in records:
        path = ROOT / r['path']
        if path.stat().st_size != r['size_bytes'] or digest(path) != r['sha256']:
            raise ValueError('manifest content mismatch: ' + r['path'])
    return package


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Refresh only after all builds, reports and logs are final')
    parser.add_argument('--negative', choices=['aggregate', 'content'])
    args = parser.parse_args()
    if args.write and args.negative:
        parser.error('negative tests never write the manifest')
    if args.write:
        create()
    package = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if args.negative:
        package['files'][0]['sha256'] = '0' * 64
        if args.negative == 'content':
            package['package_sha256'] = identity(package['files'])
    verify(package)
    print(json.dumps(dict(package_sha256=package['package_sha256'], files=len(package['files']),
                          size_bytes=sum(r['size_bytes'] for r in package['files']), status=package['status'])))


if __name__ == '__main__':
    main()
