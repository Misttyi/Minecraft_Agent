"""Standalone continuous HTML review windows from original recorded boundary pixels."""
import base64,io,json,html
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from .record import ROOT,H,digest
from .analyze import read,dump_rows

@lru_cache(maxsize=2)
def recording(source):
    folder=(ROOT/source).parent
    with np.load(folder/'boundaries.npz',allow_pickle=False) as a:frames=a['pov'].copy()
    return read(folder/'trace.json'),frames,digest(ROOT/source)

def render(source,start,stop,path,title):
    m,all_frames,sha=recording(source)
    if not 0<=start<stop<=len(m['actions']):raise ValueError('window bounds')
    frames=all_frames[start:stop+1]
    images=[]
    for frame in frames:
        f=io.BytesIO();Image.fromarray(frame).save(f,format='PNG')
        images.append('data:image/png;base64,'+base64.b64encode(f.getvalue()).decode())
    boundaries=[]
    for i in range(start,stop+1):
        t=m['trace'][i];a=m['actions'][i] if i<stop else None
        boundaries.append(dict(index=i,state=t['state'],ticks=t['ticks'],action=a,diagnostic=t.get('diagnostic')))
    payload=dict(title=title,source=source,sha256=sha,start=start,stop=stop,frames=images,boundaries=boundaries,
        recording_stop=m.get('recording_stop'),pending_dispatch=m.get('pending_dispatch',[]))
    raw=json.dumps(payload,ensure_ascii=False).replace('</','<'+chr(92)+'/')
    template='<!doctype html><meta charset="utf-8"><title>V2 continuous replay</title><style>body{font:16px sans-serif;max-width:1050px;margin:auto;padding:20px;background:#17202b;color:#eee}img{width:384px;height:384px;image-rendering:pixelated;background:black}main{display:flex;gap:20px}pre{white-space:pre-wrap;font:13px monospace}input{width:80%}button{padding:8px;margin:5px}small{color:#c9d2df}</style><h1 id="title"></h1><p id="source"></p><small>原始连续边界；动作行 i 使用边界 i，后态为 i+1。末帧无动作。teacher_only / uncertain 不属于学生候选。</small><p><button id="play">播放/暂停</button><button id="prev">上帧</button><button id="next">下帧</button><input type="range" id="slider" min="0" step="1"></p><main><img id="frame"><pre id="state"></pre></main><details><summary>老师诊断（不进入学生输入）</summary><pre id="diag"></pre></details><script>const data=__PAYLOAD__;let at=0,timer=null;let el=id=>document.getElementById(id);el(\'title\').textContent=data.title;el(\'source\').textContent=data.source+\' [\'+data.start+\',\'+data.stop+\') SHA256=\'+data.sha256;el(\'slider\').max=data.frames.length-1;function show(i){at=Math.max(0,Math.min(i,data.frames.length-1));el(\'slider\').value=at;el(\'frame\').src=data.frames[at];const b=data.boundaries[at];el(\'state\').textContent=JSON.stringify({boundary:b.index,tick:b.ticks,action:b.action,standard_state:b.state},null,2);el(\'diag\').textContent=JSON.stringify(b.diagnostic,null,2)}el(\'slider\').oninput=e=>show(+e.target.value);el(\'prev\').onclick=()=>show(at-1);el(\'next\').onclick=()=>show(at+1);el(\'play\').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{if(at===data.frames.length-1){clearInterval(timer);timer=null}else show(at+1)},250)};show(0)</script>'
    terminal='<p>原录制停止原因：'+html.escape(str(m.get('recording_stop')))+'；未完成宏调度数：'+str(len(m.get('pending_dispatch',[])))+'。未完成动作不计入回放中的完整动作。</p>'
    template=template.replace('<main>',terminal+'<main>')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(template.replace('__PAYLOAD__',raw),encoding='utf8')
    return dict(path=path.relative_to(ROOT).as_posix(),source=source,start=start,stop=stop,source_sha256=payload['sha256'],replay_sha256=digest(path),title=title)

def main():
    def lines(path):return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()] if path.exists() else []
    hunts=lines(H/'hunt_attempts.jsonl');meals=lines(H/'meal_chains.jsonl');events=lines(H/'events.jsonl')
    choices=[]
    for side in ('train','validation'):
        for good in (True,False):
            selected=[x for x in hunts if x['split']==side and x['low_food_survive_day'] and x['complete_fact_chain']==good]
            if selected:
                x=selected[0];choices.append((x['source'],x['replay_start'],x['stop'],side+'_low_food_'+('success' if good else 'failure')))
        for meat in ('beef','porkchop','mutton','chicken','rabbit','cooked_beef','cooked_porkchop','cooked_mutton','cooked_chicken','cooked_rabbit'):
            selected=[x for x in meals if x['split']==side and x['meat']==meat]
            if selected:
                x=selected[0];choices.append((x['source'],max(0,x['start']-1),x['stop'],side+'_meal_'+meat))
            else:
                actual=[e for e in events if e['split']==side and e.get('meat')==meat and e['event']=='actual_meal']
                if actual:
                    e=actual[0];choices.append((e['source'],max(0,e['step']-4),e['step']+1,
                        side+'_actual_meal_without_explicit_equip_'+meat))
        selected=[x for x in events if x['split']==side and x['event']=='dig_or_seal']
        if selected:
            x=selected[0];same=[e for e in selected if e['episode_id']==x['episode_id']]
            count=len(recording(x['source'])[0]['actions'])
            choices.append((x['source'],max(0,min(e['step'] for e in same)-1),
                min(count,max(e['step'] for e in same)+6),side+'_dig_seal_attempt'))
    episodes=lines(ROOT/'runs/demo/phase0_v2_supplement/episodes.jsonl')
    # Append restored-world reviews; keep the original representative replay names.
    for review in lines(H/'manual_chain_reviews.jsonl'):
        if int(review['episode_id'].split('_')[0])<=16:continue
        ep=next(e for e in episodes if e['episode_id']==review['episode_id'])
        result='reviewed_chain' if review.get('complete_chain_confirmed') else review.get('review_failure','unaccepted_chain')
        title=ep['split']+'_'+review['episode_id']+'_'+review.get('species','hunt')+'_'+result
        choices.append((ep['source'],review.get('replay_start',max(0,review['start']-1)),
                        min(ep['completed_actions'],review.get('replay_stop',review['stop'])),title))
    for review in lines(H/'manual_meal_reviews.jsonl'):
        if int(review['episode_id'].split('_')[0])<=16:continue
        ep=next(e for e in episodes if e['episode_id']==review['episode_id'])
        choices.append((ep['source'],review['start'],min(ep['completed_actions'],review['stop']),
                        ep['split']+'_'+review['episode_id']+'_reviewed_meal_'+review['meat']))
    for review in lines(H/'manual_event_reviews.jsonl'):
        ep=next(e for e in episodes if e['episode_id']==review['episode_id'])
        title=ep['split']+'_'+review['event']
        choices.append((ep['source'],review['start'],review['last'],title))
        if ep['completed_actions']>review['last']:
            choices.append((ep['source'],review['last'],ep['completed_actions'],title+'_subsequent_attempt'))
    for side in ('train','validation'):
        deaths=[e for e in episodes if e['split']==side and e.get('last_life',1)<=0 and e['completed_actions']>0]
        if deaths:
            x=deaths[0];choices.append((x['source'],0,x['completed_actions'],side+'_death_failure'))
    incomplete=[e for e in episodes if e.get('pending_dispatch',0)>0 and e['completed_actions']>0]
    if incomplete:
        x=incomplete[0];choices.append((x['source'],max(0,x['completed_actions']-24),x['completed_actions'],'uncertain_interrupted_macro'))
    if not choices:
        selected=[x for x in episodes if x['completed_actions']>0]
        if selected:
            x=selected[0];choices.append((x['source'],0,min(160,x['completed_actions']),'representative_initial_attempt'))
    records=[]
    for source,start,stop,title in choices:
        if stop>start:records.append(render(source,start,stop,H/'replays'/(title+'.html'),title))
    dump_rows(H/'replay_index.jsonl',records);print('replay_windows',len(records))
if __name__=='__main__':main()
