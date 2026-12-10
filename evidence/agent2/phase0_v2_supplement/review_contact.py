"""Display every original boundary in an explicit review interval; never edits raw pixels."""
import argparse,json
import numpy as np
from PIL import Image,ImageDraw
from .record import H,OUT,digest

def main():
 p=argparse.ArgumentParser();p.add_argument('--episode',required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--last',type=int,required=True);p.add_argument('--name',required=True);a=p.parse_args()
 ledger=json.loads((H/'live_accounting/ledger.json').read_text(encoding='utf8'))
 if a.episode not in ledger['attempts'] or not a.name.replace('_','').isalnum():raise ValueError('review identity')
 folder=OUT/'raw'/a.episode;actions=[json.loads(x) for x in (folder/'dispatch.jsonl').read_text(encoding='utf8').splitlines()]
 steps=list(range(a.start,a.last+1));assert steps and a.start>=0
 pages=[];hashes=[]
 for page in range((len(steps)+23)//24):
  target=H/'replay_review'/(a.name+'_'+str(page)+'.png')
  if target.exists():raise ValueError('review sheet already exists')
  im=Image.new('RGB',(768,656),'white');draw=ImageDraw.Draw(im)
  for j,i in enumerate(steps[page*24:(page+1)*24]):
   stem=folder/'boundaries'/('%06d'%i);b=json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
   with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:frame=Image.fromarray(z['pov']).resize((128,128),Image.Resampling.NEAREST)
   x=j%6*128;y=j//6*164;im.paste(frame,(x,y));action=actions[i] if i<len(actions) else {}
   draw.text((x,y+129),str(i)+' '+action.get('macro','end'),fill='black')
   draw.text((x,y+143),str(int(b['ticks']))+' f'+str(int(b['food']))+' '+str(action.get('phase_id','')),fill='black')
   hashes.append(dict(step=i,json_sha256=digest(stem.with_suffix('.json')),pov_npz_sha256=digest(stem.with_suffix('.npz'))))
  im.save(target);pages.append(target.name)
 index=dict(episode_id=a.episode,start=a.start,last=a.last,pages=pages,boundary_hashes=hashes,review_status='awaits_human_or_agent_visual_inspection')
 (H/'replay_review'/(a.name+'_index.json')).write_text(json.dumps(index,ensure_ascii=False)+'\n',encoding='utf8');print(json.dumps(dict(pages=pages,boundaries=len(steps))))
if __name__=='__main__':main()
