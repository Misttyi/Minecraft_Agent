import json,unittest,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .corrections import CorrectionExpert,forward_path,project,block_roi,FOCAL
from mc_rl.features import snapshot
from mc_rl.macros import action_mask
from mc_rl.privileged import grid_index
H=Path(__file__).resolve().parent
OLD=H.with_name('phase2_expert_repair')
class Tests(unittest.TestCase):
    def test_camera_axes(self):
        s=dict(yaw=0,pitch=0)
        self.assertAlmostEqual(project(s,(0,1.62,4))[0],31.5)
        self.assertLess(project(s,(2,1.62,4))[0],31.5)
        self.assertGreater(project(s,(-2,1.62,4))[0],31.5)
        self.assertAlmostEqual(project(s,(-4,1.62,4))[0],31.5+FOCAL)
    def test_path_geometry(self):
        s=snapshot({});s.update(x=.5,y=64.,z=.5,yaw=0,pitch=0)
        grid=np.ones(3969,int)
        for x in range(-10,11):
            for z in range(-10,11):grid[grid_index(x,-1,z)]=4
        p=dict(grid=grid)
        self.assertEqual(forward_path(s,p),'forward')
        grid[grid_index(0,0,1)]=4;self.assertEqual(forward_path(s,p),'forward_jump')
        grid[grid_index(0,2,1)]=4;self.assertIsNone(forward_path(s,p))
        grid[grid_index(0,0,1)]=7;self.assertIsNone(forward_path(s,p))
    def test_fractional_height_is_not_alone_rejection(self):
        s=snapshot({});s.update(x=.5,y=64.4,z=.5,yaw=0,pitch=0)
        grid=np.ones(3969,int)
        for x in range(-10,11):
            for z in range(-10,11):grid[grid_index(x,-1,z)]=4
        self.assertEqual(forward_path(s,dict(grid=grid)),'forward')
    def test_real_pixel_and_mask_gate(self):
        f=OLD/'real/03_91032003';r=json.loads((f/'boundaries.jsonl').read_text().splitlines()[0]);a=np.load(f/'pre_000000.npz')
        ex=CorrectionExpert();s=r['state_before'];p=r['priv'];mask=a['mask'].copy()
        q=ex.query(s,p,a['pov'],mask,r['condition']);self.assertIsNotNone(q['action']);self.assertGreaterEqual(q['pixel_evidence']['visible_pixels'],12)
        self.assertIsNone(ex.query(s,p,np.zeros_like(a['pov']),mask,r['condition'])['action'])
        self.assertIsNone(ex.query(s,p,a['pov'],np.zeros_like(mask),r['condition'])['action'])

def diagnose():
    results=[];pics=[]
    for folder,index in [('01_91032003',2),('01_91032003',9),('02_91031611',203),('03_91032003',0)]:
        f=OLD/'real'/folder;r=json.loads((f/'boundaries.jsonl').read_text().splitlines()[index]);a=np.load(f/('pre_%06d.npz'%index))
        q=CorrectionExpert().query(r['state_before'],r['priv'],a['pov'],a['mask'],r['condition'])
        row=dict(folder=folder,index=index,old=r['candidate'],new=q,old_target_projection=project(r['state_before'],r['candidate']['target']))
        results.append(row)
        im=Image.fromarray(a['pov']).resize((384,384),Image.Resampling.NEAREST);d=ImageDraw.Draw(im)
        if q['pixel_evidence']:
            b=q['pixel_evidence']['box'];d.rectangle(tuple(v*6 for v in b),outline='cyan',width=2)
        p=row['old_target_projection']
        if p:
            x,y=p[0]*6,p[1]*6;d.ellipse((x-4,y-4,x+4,y+4),outline='red',width=2)
        canvas=Image.new('RGB',(384,420),'#222');canvas.paste(im);ImageDraw.Draw(canvas).text((0,386),folder+':'+str(index)+' old=red new=cyan\nnew action='+str(q['action']),fill='white');pics.append(canvas)
    sheet=Image.new('RGB',(768,840));
    for i,im in enumerate(pics):sheet.paste(im,(i%2*384,i//2*420))
    sheet.save(H/'calibration_review.png');(H/'calibration.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print(json.dumps(results))
if __name__=='__main__':
    unittest.main(exit=False);diagnose()
