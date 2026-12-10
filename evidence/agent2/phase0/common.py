"""Phase 0 data contract helpers. No environment startup or parameter updates."""
import hashlib
import json
import re
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'runs/demo/phase0_v1'
REC = OUT / 'raw/recovery_v4_source'
SCHEMA = 'phase0.v1'
KEYS = ('pov', 'vec', 'mask', 'labels')
VOCAB = dict(navigation='search approach avoid reacquire', gathering='locate harvest pickup',
 hunting='find track approach strike pickup', food='prepare equip consume', combat='assess engage retreat',
 crafting='process_materials make_table place_table return_table make_tools make_supplies',
 shelter='site dig seal verify', recovery='leave_water restore_air unstick reorient',
 survival='plan_dusk hold_night resume_day')

def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def write(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in records), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rel(path):
    return Path(path).relative_to(ROOT).as_posix()

def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in KEYS}

def replay(path):
    with np.load(path, allow_pickle=False) as f:
        if 'meta' in f:
            m = json.loads(str(f['meta']))
            return m['trace'], f['frames'], m
        return json.loads(str(f['trace'])), np.concatenate([f['pov'], f['final_pov'][None]]), json.loads(str(f['metadata']))

def runs(indices):
    result = []
    for i in sorted(set(indices)):
        if result and result[-1][1] == i:
            result[-1][1] = i+1
        else:
            result.append([i,i+1])
    return result

def forbidden():
    reasons = {s: 'official_evaluation' for s in (11,23,47,83,149,211,307,401,503,607)}
    for s in (*range(3811,3814),*range(3840,3843),*range(3860,3869),*range(3884,3887),3876):
        reasons[s] = 'student_development_or_frozen'
    for directory in ('recheck', 'wood_audit'):
        for p in (ROOT/'evidence/agent2'/directory).rglob('*.npz'):
            for token in re.findall(r'(?<!\d)\d{4}(?!\d)', p.stem):
                reasons[int(token)] = 'teacher_recheck_or_diagnostic_world'
    return reasons

def dry(r):
    return r.get('foot') == 1 and r.get('ground') in (2,3,4,5,6,9) and r.get('air',0) >= 300

def gained(a,b,k):
    return k in a and k in b and b[k] > a[k]

def hit(a,b):
    """Conservative close-range ray + same living entity health decrease."""
    ray = a.get('ray') or ''
    if b['macro'] != 'attack' or not ray.startswith(('entity:Cow@','entity:Pig@')):
        return False
    try:
        if float(ray.split('@')[1]) > 3.2: return False
    except (ValueError,IndexError): return False
    if a.get('hand')!='wooden_sword': return False
    def individuals(r):
        # Older fresh recordings store absolute entity coordinates in a separate
        # identity/health packet. Convert them to player-relative coordinates.
        known={e['id']:e for e in r.get('targets',[]) if e.get('id') and 'life' in e and 'dx' in e}
        for e in r.get('livestock',[]):
            if e.get('id') and all(k in e for k in ('x','y','z','life')):
                known.setdefault(e['id'],dict(e,dx=e['x']-r['x'],dy=e['y']-r['y'],dz=e['z']-r['z']))
        return known
    before,after=individuals(a),individuals(b)
    kind = ray.split(':')[1].split('@')[0]
    depth=float(ray.split('@')[1]); yaw=math.radians(a['yaw']); pitch=math.radians(a['pitch'])
    x,y,z=(-math.sin(yaw)*math.cos(pitch)*depth,-math.sin(pitch)*depth,math.cos(yaw)*math.cos(pitch)*depth)
    close=[k for k,e in before.items() if e.get('name')==kind and abs(e['dx']-x)<.75 and abs(e['dz']-z)<.75 and e['dy']-.3<=y+1.62<=e['dy']+(1.8 if kind=='Cow' else 1.3)]
    return len(close)==1 and close[0] in after and after[close[0]]['life']<before[close[0]]['life']
