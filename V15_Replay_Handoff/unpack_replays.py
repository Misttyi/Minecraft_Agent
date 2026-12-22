"""Reconstruct one read-only V15 dataset from eight independent ZIPs. Python 3.8+."""
from pathlib import Path, PurePosixPath
import hashlib, json, shutil, subprocess, sys, zipfile

ROOT = Path(__file__).resolve().parent

def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B unpack_replays.py NEW_DIRECTORY")
    target = Path(sys.argv[1]).resolve()
    catalog = json.loads((ROOT / 'packages.json').read_bytes())
    packages = json.loads((ROOT / 'manifest.json').read_bytes())['packages']
    if len(catalog) != 8 or set(packages) != {Path(p['file']).stem for p in catalog}:
        raise ValueError('Incomplete archive list')
    for item in catalog:
        archive = ROOT / item['file']
        if archive.parent != ROOT or archive.stat().st_size != item['bytes'] or digest(archive) != item['sha256']:
            raise ValueError('Check archive: ' + str(archive))
    target.mkdir(parents=True, exist_ok=False)
    reports = {'manifest.json', 'validation.json', 'validation_summary.md', 'SHA256SUMS.txt'}
    for i, item in enumerate(catalog):
        archive = ROOT / item['file']
        print('Reading', archive.name, flush=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                rel = PurePosixPath(member.filename).relative_to(archive.stem)
                if rel.as_posix() in reports or (i and rel.parts[0] != 'replays'):
                    continue
                dst = (target / rel).resolve()
                if target not in dst.parents or '..' in rel.parts:
                    raise ValueError('Invalid path')
                dst.parent.mkdir(exist_ok=True, parents=True)
                with z.open(member) as src, dst.open('xb') as fp:
                    shutil.copyfileobj(src, fp)
    for name in reports:
        src = ROOT / ('index/SHA256SUMS.txt' if name == 'SHA256SUMS.txt' else name)
        shutil.copyfile(src, target / name)
    subprocess.run([sys.executable, '-B', 'verify_replay_package.py'], cwd=target, check=True)

if __name__ == '__main__':
    main()
