"""Human inspection sheets. Numbers identify the untouched pre-action frames."""
import gzip,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from mc_rl.macros import MACROS
from .register import D

def sheet(images,out,cols=9):
    w,h=116,133
    im=Image.new('RGB',(cols*w,((len(images)+cols-1)//cols)*h))
    draw=ImageDraw.Draw(im)
    for j,(p,label) in enumerate(images):
        x,y=j%cols*w,j//cols*h
        im.paste(Image.fromarray(p).resize((112,112),0),(x,y))
        draw.text((x,y+112),label,fill='white')
    im.save(out)

def inspect(path,steps,out):
    images=[]
    if (path/'actions.npz').exists():
        f=np.load(path/'boundaries.npz')['pov']
        actions=[MACROS[a] for a in np.load(path/'actions.npz')['labels']]
    else:
        f=np.load(path/'frames.npz')['pov']
        actions=[json.loads(l)['action'] for l in gzip.open(path/'trace.jsonl.gz')]
    for i in steps:
        images.append((f[i],str(i)+' '+(actions[i] if i<len(actions) else 'end')))
    sheet(images,out)

if __name__=='__main__':
    inspect(Path(sys.argv[1]),[int(k) for k in sys.argv[2].split(',')],sys.argv[3])

def contrasts():
    """Native before, immediate after and negative controls. Captions use pre-action indices."""
    examples={
        96241701:[44,45,46,47,48,49],
        96241707:[51,52,53,54,147,148,149,150,151,152,153,154,155,156,160,161,165,173,174,175,181,182,183,620],
        96241713:[26,27,28,29,30,31,103,104,105,106,107,108,118,119,123,125,144,145,146,147,148,149,150,151],
        96241716:[75,76,77,89,90,187,188,189,190,191,192,193,194,195,196],
        96241723:[53,54,75,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375],
        96241711:[221,230,239,500,501],
        96241719:[193,194,195,196,197,198,199],
        96241704:[51,52,53,350,351,352,353,354]}
    out=D/'contrasts'
    out.mkdir(exist_ok=True)
    for seed,ids in examples.items():
        inspect(D/'raw'/str(seed),ids,out/(str(seed)+'.png'))
