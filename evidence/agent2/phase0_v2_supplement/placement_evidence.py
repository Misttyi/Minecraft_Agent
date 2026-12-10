"""Reconcile actual placement consumption when pickup masks a macro-level inventory decrease."""
from .record import ROOT,H,digest
from .analyze import read,dump_rows
import json,math

def reconcile(event,folder):
    start,end=event['tick_before'],event['tick_after']
    substeps=folder/'substeps';hint=int(start/8)-1
    prior=substeps/('%06d.json'%hint)
    rows=[]
    if hint>=0 and prior.exists() and read(prior)['info']['survival_steps']==start:
        # The arithmetic is only a location hint; every returned clock below is verified.
        for index in range(hint,int(math.ceil(end/8))+2):
            path=substeps/('%06d.json'%index)
            if not path.exists():break
            row=read(path);tick=row['info']['survival_steps']
            rows.append((path,row))
            if tick>=end:break
    else:
        previous=None
        for path in sorted(substeps.glob('*.json')):
            row=read(path);tick=row['info']['survival_steps']
            if tick<=start:previous=(path,row)
            elif tick<=end:
                if not rows and previous is not None:rows.append(previous)
                rows.append((path,row))
            else:break
    consumptions=[]
    for (before_path,before),(after_path,after) in zip(rows,rows[1:]):
        tb,ta=before['info']['survival_steps'],after['info']['survival_steps']
        material=after['action'].get('place')
        if material not in ('dirt','cobblestone') or not start<=tb<ta<=end:continue
        old,new=before['raw']['inventory'][material],after['raw']['inventory'][material]
        if new>=old:continue
        consumptions.append(dict(material=material,before=old,after=new,tick_before=tb,tick_after=ta,
            before_source=before_path.relative_to(ROOT).as_posix(),after_source=after_path.relative_to(ROOT).as_posix(),
            before_sha256=digest(before_path),after_sha256=digest(after_path)))
    overhead=event['top_cell_before']==event['top_cell_after'] and event['top_code_before']==1 and event['top_code_after'] not in (None,0,1,7,8)
    return dict(episode_id=folder.name,step=event['step'],tick_before=start,tick_after=end,
        macro_net_dirt_delta=event['dirt_delta'],macro_net_cobblestone_delta=event['cobblestone_delta'],
        top_cell_before=event['top_cell_before'],top_cell_after=event['top_cell_after'],
        top_code_before=event['top_code_before'],top_code_after=event['top_code_after'],
        placement_consumptions=consumptions,seal_confirmed=bool(consumptions) and overhead,
        basis='measured placement-substep inventory decrease plus same-absolute-cell air-to-solid change')

def main():
    events=[json.loads(x) for x in (H/'events.jsonl').read_text(encoding='utf8').splitlines()]
    records=[reconcile(e,(ROOT/e['source']).parent) for e in events if e['event']=='dig_or_seal' and e['macro']=='seal_above']
    dump_rows(H/'seal_placement_evidence.jsonl',records)
    print(json.dumps(dict(seal_attempts=len(records),confirmed=sum(e['seal_confirmed'] for e in records))))
if __name__=='__main__':main()
