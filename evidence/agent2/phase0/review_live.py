"""One contact sheet per evidenced new chain/split. Observation indices are from original recordings."""
from PIL import Image,ImageDraw
from evidence.agent2.phase0.common import HERE,ROOT,rows,write,replay,sha,rel

def main():
    out=HERE/'review'
    chosen={}
    for r in rows(HERE/'live_events.jsonl'):
        if r['success'] and r.get('eligible',True): chosen.setdefault((r['chain'],r['split']),r)
    entries=[]
    for (name,side),r in chosen.items():
        t,frames,m=replay(ROOT/r['replay'])
        lo,hi=r['start'],r['stop']
        ids=sorted({j for j in (lo,(lo+hi)//2,r.get('hit_action'),r.get('separation'),r.get('landed'),hi) if j is not None})
        if r.get('hit_action') is not None: ids=sorted(set(ids)|{r['hit_action']+1})
        sheet=Image.new('RGB',(160*len(ids),222),'white');draw=ImageDraw.Draw(sheet)
        for k,j in enumerate(ids):
            row=t[j];x=160*k
            sheet.paste(Image.fromarray(frames[j]).resize((154,154),Image.Resampling.NEAREST),(x,0))
            draw.multiline_text((x+2,155),f"obs {j} / {int(row['ticks'])} ticks\n{row['macro']} / hp {row['life']:g}\nair {row['air']:g} foot {row['foot']}\nnear {row.get('nearest_hostile')}",fill='#142333')
        p=out/f'live_{name}_{side}.png';sheet.save(p)
        entries.append(dict(chain=name,split=side,seed=r['seed'],replay=r['replay'],replay_sha256=sha(ROOT/r['replay']),
                            actions=[lo,hi],observations=ids,keyframes=rel(p),image_sha256=sha(p),episode_died=m['episode']['died']))
    write(HERE/'live_review_cases.jsonl',entries)
    print('Rendered',len(entries),'representative cases')
if __name__=='__main__':main()
