"""Build standalone V15 evidence pages from the frozen Agent 4 archives.

Run with -B, Python 3.8+, NumPy and Pillow with WebP. Never imports the policy.
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'evidence/agent4/v15'
COMMIT = '9f4a8de98940ed7977519a627dfaa25491017f8c'
PARTS = {
    'P0': '024051b1308bb6a2c8cf26e0a1b42776cb664792bad7eb0555c344cfc9d580f8',
    'P1_01': '6ae323813a8e5fc6223a8383cfd57a4a04cb7d8f93bf365f8c3c3577fdfcda58',
    'P1_02': 'd245a6a7f1b9772b7944628fe45a428346edd2337af35c9e55b7edb21e9d2784',
}
NAMES = dict(survive_day='全天生存', hunt='狩猎', eat='进食', torch='煤炭与火把',
             craft='合成', tools='制作工具', wood='采木', shelter='庇护', nightfall='入夜')
CASES = {
    'survive_day_149': '从首木到木镐，随后获肉、进食并满足庇护条件。正式组同种子存活 23,996 刻，属于另一次运行。',
    'survive_day_11': '取得肉后没有记录到进食。9,330 刻起持续潜行守夜至终局。',
    'survive_day_83': '专项在 2,899 刻死亡。该局未记录可核实的死因。',
    'hunt_83': '取得首块肉后累计获得三块肉。以库存增量确认获取。',
    'hunt_211': '取得首块肉并达标，未达到累计三块肉的里程碑。',
    'hunt_47': '共执行 14 次攻击，未获得肉。攻击次数无法证明命中。',
    'eat_47': '依次获得肉、主手持肉、进食，终局饱食度达到 20。',
    'eat_211': '首次获肉后切换到手持肉，随后记录到进食。',
    'eat_11': '未记录首肉和进食。可检查攻击前后的画面和物品变化。',
    'torch_11': '取得木镐、圆石和煤，合成并放置火把。',
    'torch_149': '6,633 刻获得煤，6,641 刻合成火把，6,657 刻确认放置。',
    'torch_47': '已制作木镐并获得圆石，未取得煤，火把链中断。',
    'wood_47': '核对累计获得一根、三根、五根原木的边界。',
    'craft_83': '本局在 680 刻放置工作台。逐刻示例 craft_83.html 为另一次独立录制。',
    'tools_149': '制作工作台和木制工具，随后手持木剑。',
    'shelter_11': '核对挖掘深度、封顶及停留条件。封顶判据与放置动作分开记录。',
    'nightfall_149': '白天满足庇护条件，持续至黄昏和夜晚。',
}
LABELS = dict(log1='首根原木', log3='累计三根原木', log5='累计五根原木', planks='木板',
              stick='木棍', table='合成工作台', placed='放置工作台', sword='木剑',
              pickaxe='木镐', wield='手持木剑', meat1='首次获肉', meat3='累计三块肉',
              healthy='终局生命 ≥ 14', hold='主手持肉', ate='进食', fed='终局饱食达标',
              dig1='深度一格', dig2='深度两格', dig3='深度三格', sealed='满足封顶判据',
              stay='封顶后停留达标', shelter='首次满足庇护条件', dusk='黄昏', night='夜晚',
              t6000='存活至正午', t12000='存活至日落', t18000='存活至午夜',
              t24000='存活达标 ≥ 23,800 刻', cobble='圆石', coal='获得煤',
              torch='合成火把', light='放置火把', quick='快速封顶', speed='速通',
              unhurt='全程无伤', full='吃肉后满饱食', early='提前封顶', flawless='全天无伤',
              well_fed='终局饱食 ≥ 18', hunter='无伤获三肉', lit2='放下两支火把')
FIELDS = 'life food hand air meat log planks stick crafting_table wooden_sword wooden_pickaxe cobblestone coal torch sky depth sealed score'.split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dumps(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')


def frame_data(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'WEBP', lossless=True, method=2)
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        if not np.array_equal(np.asarray(im.convert('RGB')), arr):
            raise ValueError('RGB mismatch after lossless encoding')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def read_case(z, folder, record):
    npz = z.read(folder + 'frames.npz')
    packed = z.read(folder + 'trace.jsonl.gz')
    original = json.loads(z.read(folder + 'result.json'))
    for k in ('task','seed','success','ticks','milestones','achievements','events','score','weights','rng','version','size','alive'):
        assert original[k] == record[k], (folder, k)
    assert digest(npz) == record['frames_sha256'] and digest(packed) == record['trace_sha256']
    with np.load(io.BytesIO(npz), allow_pickle=False) as f:
        ticks, rgb = f['ticks'], f['pov']
    rows = [json.loads(line) for line in gzip.decompress(packed).splitlines()]
    assert len(rows) == record['decisions'] and Counter(r['action'] for r in rows) == record['counts']
    assert rgb.shape == (len(ticks),record['size'],record['size'],3) and rgb.dtype == np.uint8
    expect = [0]
    for r in rows:
        assert r['tick'] == expect[-1] < r['end']
        if r['action'] == 'attack':
            expect.extend(r['tick']+j for j in (4,12) if r['tick']+j < r['end'])
        expect.append(r['end'])
    assert expect == ticks.tolist() and expect[-1] == record['ticks']
    assert rows[-1]['score'] == record['score']
    return expect, rgb, rows


def timeline(k, record, ticks, rows):
    end = {r['end']: i for i,r in enumerate(rows)}
    where = {t:i for i,t in enumerate(ticks)}
    events = []
    def add(t, kind, title):
        assert t in end
        events.append([where[t],kind,title])
    for field, kind in [('milestones','里程碑'),('achievements','成就')]:
        for label,t in record[field].items():
            add(t,kind,LABELS.get(label,label))
    if record['task'] == 'survive_day':
        for name,title in [('planks','木板'),('stick','木棍'),('wooden_sword','木剑'),('wooden_pickaxe','木镐'),('meat','获得肉')]:
            first = next((r for r in rows if r.get(name,0)>0),None)
            if first:
                add(first['end'],'库存',title)
        for r in rows:
            if r['action']=='eat' and (r['meat']<r['meat_before'] or r['food']>r['food_before']):
                add(r['end'],'动作','进食')
    if k == 'survive_day_149':
        a,b = (rows[end[t]] for t in (8879,9633))
        assert [where[t] for t in (8879,9633,23999)] == [813,846,1544]
        assert (a['action'],a['meat_before'],a['meat'],a['food_before'],a['food']) == ('eat',2,1,18,20)
        assert record['events']['ate']==1 and record['milestones']['shelter']==9633
        assert (b['action'],b['sky'],b['depth'],b['sealed'])==('forward_jump',0,5,1)
        assert rows[end[9393]]['sealed']==1 and rows[end[9393]]['sky']==1
        add(9393,'状态','已有封顶计数，仍可见天空')
    if k=='survive_day_11':
        assert all(r['action']=='sneak' for r in rows if r['tick']>=9330)
        add(9330,'动作','开始持续潜行')
    attack = next((r for r in rows if r['action']=='attack'),None)
    if attack:
        add(attack['end'],'动作','首次攻击结束')
    add(ticks[-1],'结算','终局存活' if record['alive'] else '终局死亡')
    return sorted(events,key=lambda a:a[0])


def build_case(k,record,ticks,rgb,rows,out,part,pool):
    events = timeline(k,record,ticks,rows)
    first = {f:rows[0][f+'_before'] for f in ('hand','food','life','meat')}
    first['wooden_pickaxe'] = rows[0].get('picks_before')
    actions = [[r['tick'],r['end'],r['action'],r['source'],r['condition'],
                [r.get(f) for f in FIELDS]] for r in rows]
    meta = {f:record[f] for f in ['task','seed','success','score','ticks','alive','decisions','size',
                                  'version','rng','events','frames_sha256','trace_sha256','weights']}
    meta.update(title=NAMES[record['task']],summary=CASES[k],part=part,commit=COMMIT,
                frames=len(ticks),extras=len(ticks)-1-len(rows),file='v15_'+k+'_macro.html')
    page = Path(__file__).with_name('macro_player.html').read_text(encoding='utf8')
    data = dict(meta=meta,ticks=ticks,keys=FIELDS,first=first,actions=actions,events=events)
    frames = list(pool.map(frame_data,rgb,chunksize=16))
    page = page.replace('@@DATA@@',dumps(data)).replace('@@FRAMES@@',dumps(frames))
    target = out/meta['file']
    target.write_bytes(page.encode('utf8'))
    print(k,len(ticks),target.stat().st_size,flush=True)
    return dict(meta,html_sha256=digest(target.read_bytes()),points=[[ticks[i],kind,title] for i,kind,title in events])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',type=Path,help='Directory containing V15_Replay_P0.zip and optional P1 ZIPs')
    parser.add_argument('out',type=Path,help='Separate output directory for QA before integration')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--comparison',action='store_true',help='Include all four P1 comparison pages')
    parser.add_argument('--curated',type=Path,help='Also stage the smaller course selection here')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Integrity checks require assertions')
    args.out.mkdir(parents=True,exist_ok=True)
    results = json.loads((SOURCE/'status.json').read_bytes())['results']
    records = {r['task']+'_'+str(r['seed']):r for r in results}
    if args.curated and args.curated.resolve()==args.out.resolve():
        parser.error('Choose different output folders for review and course pages')
    for part,sha in PARTS.items():
        path=args.archives/('V15_Replay_'+part+'.zip')
        if part=='P0' or args.comparison or path.exists():
            assert digest(path.read_bytes())==sha,path
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        export(args,records,pool)


def export(args,records,pool):
    audited, pages = {}, {}
    for part,sha in PARTS.items():
        path = args.archives/('V15_Replay_'+part+'.zip')
        if part!='P0' and not args.comparison and not path.exists():
            continue
        assert digest(path.read_bytes())==sha,path
        with ZipFile(path) as z:
            assert z.testzip() is None
            n = total = 0
            for file in z.namelist():
                if not file.endswith('/frames.npz'):
                    continue
                task,seed = file.split('/')[-3:-1]
                k=task+'_'+seed
                ticks,rgb,rows = read_case(z,file[:-10],records[k])
                n+=1
                total+=len(ticks)
                if k in CASES and (args.comparison or part=='P0' or k=='survive_day_83'):
                    assert k not in pages
                    pages[k]=build_case(k,records[k],ticks,rgb,rows,args.out,part,pool)
            assert (n,total)=={'P0':(13,8668),'P1_01':(5,5056),'P1_02':(10,10320)}[part]
            audited[part]=dict(episodes=n,frames=total,sha256=sha)
    assert sum(p['part']=='P0' for p in pages.values())==13
    if args.comparison:
        assert pages.keys()==CASES.keys()
    ordered = [pages[k] for k in CASES if k in pages]
    print('Verified',audited)
    for out in (args.out,args.curated):
        if out is None:
            continue
        out.mkdir(parents=True,exist_ok=True)
        selected=ordered
        if out==args.curated:
            selected=[p for p in ordered if p['part']=='P0' or p['task']=='survive_day']
            for p in selected:
                shutil.copyfile(args.out/p['file'],out/p['file'])
        for name in ('craft_83.html','specialist_highlights.html'):
            original=ROOT/'results/replay'/name
            if original.resolve()!=(out/name).resolve():
                shutil.copyfile(original,out/name)
        index_page(selected,out)
        (out/'macro_manifest.json').write_text(json.dumps(dict(commit=COMMIT,archives=audited,pages=selected),
                                              ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(out,'exported',len(selected),'pages',sum(p['frames'] for p in selected),'frames')


def index_page(pages,out):
    template = Path(__file__).with_name('macro_index.html').read_text(encoding='utf8')
    cards = []
    for p in pages:
        badge = '达标' if p['success'] else '未达标'
        cards.append(f"""<a class="case" href="{p['file']}"><div><b>{p['title']} · {p['seed']}</b>
<span class="{'ok' if p['success'] else 'fail'}">{badge}　{p['score']:g} 分</span></div>
<p>{html.escape(p['summary'])}</p><small>{p['frames']:,} 帧　/　终局 {p['ticks']:,} 刻　↗</small></a>""")
    index = template.replace('@@CARDS@@',''.join(cards)).replace('@@COUNT@@',str(len(pages)))
    (out/'00_replay_index.html').write_bytes(index.encode('utf8'))


if __name__=='__main__':
    main()
