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
