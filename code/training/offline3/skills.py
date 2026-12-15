"""Task-conditioned BC actor. Only standard features, proprioception and RGB."""
import math
import numpy as np
import torch
from torch import nn
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import expand, MACRO_INDEX
NAMES="wood craft tools torch hunt eat".split()
OPTIONS=("roam pivot run align advance fell low under above collect track pursue touch strike "
         "craft_planks craft_stick craft_table place_table craft_sword craft_pickaxe equip_sword "
         "equip_pickaxe equip_meat eat dig_down bore craft_torch place_torch back").split()
class Eyes(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for i,o,k,s in [(3,20,5,2),(20,28,3,1),(28,40,3,2),(40,48,3,1),(48,48,3,1),(48,48,3,1)]:
            layers.extend([nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU()])
        self.net=nn.Sequential(*layers,nn.Conv2d(48,4,1))
    def forward(self,x):
        return self.net(x.permute(0,3,1,2).float()/127.5-1)
    @staticmethod
    def signals(logits,kind):
        # peak, confidence at reticle, local horizontal and vertical offsets, proximity
        p=logits[:,kind].sigmoid()
        near=logits[:,kind+2].sigmoid()
        y,x=torch.meshgrid(torch.arange(16,dtype=p.dtype,device=p.device)-8,
                           torch.arange(16,dtype=p.dtype,device=p.device)-8,indexing="ij")
        w=p*(.72+.28*near)*torch.exp(-.006*(x*x+y*y))
        peak=w.flatten(1).argmax(1)
        cx,cy=(peak%16-8)[:,None,None],(peak//16-8)[:,None,None]
        r=(x-cx)**2+(y-cy)**2
        weight=p**3*torch.exp(-.135*r)
        weight=weight/weight.sum((1,2),keepdim=True).clamp_min(1e-8)
        def mean(a):return (a*weight).sum((1,2))
        return torch.stack([p.flatten(1).gather(1,peak[:,None])[:,0],p[:,8,8],mean(x)/8,mean(y)/8,mean(near)],1)
def flags(s):
    return [s["log"]>=n for n in (1,2,3)]+[s["planks"]>=n for n in (2,3,4,6,8)]+[
        s["stick"]>0,s["crafting_table"]>0,s["table_near"]>.5,s["wooden_pickaxe"]>0,
        s["wooden_sword"]>0,s["hand"]=="wooden_pickaxe",s["hand"]=="wooden_sword",
        s["coal"]>0,s["cobblestone"]>0,s["torch"]>0,s["meat"]>0,s["food"]<20,
        s["hand"] in MEAT_ITEMS,s["air"]<280,s["ticks"]>2850]
def feature(task,vis,fl,last,jam,rep,picked,pitch,clock):
    return [task==t for t in NAMES]+list(vis)+list(fl)+[last==a for a in OPTIONS]+[
        min(jam,4)/4,jam>=1,jam>=3,min(rep,6)/6,rep>=2,rep>=4,picked,pitch/90,
        abs(pitch)>65,clock]
DIM=len(NAMES)+5+23+len(OPTIONS)+10
class Reticle(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for i,o,k,s in [(3,24,5,2),(24,32,3,1),(32,40,3,2),(40,56,3,1),(56,56,3,1)]:
            layers.extend([nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU()])
        self.net=nn.Sequential(*layers,nn.Conv2d(56,2,1))
    def forward(self,x):
        return self.net(x.permute(0,3,1,2).float()/127.5-1)
def fuse(h,r,alpha,threshold):
    h=h.clone()
    h[:,:2]=h[:,:2]*(1-alpha)+r*alpha
    return h-threshold
def vision_features(h,r,c,j):
    z=Eyes.signals(fuse(h,r,c["alpha"],c["bias"]),j)
    z[:,1]=(r[:,j,8,8]-c["cut"][j]).sigmoid()
    return z
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM,160),nn.SiLU(),nn.Linear(160,128),nn.SiLU(),nn.Linear(128,len(OPTIONS)))
    def forward(self,x):return self.net(x)
class Skill:
    def __init__(self,path,task,blind=False):
        ck=torch.load(path,map_location="cpu",weights_only=True)
        self.eyes=Eyes()
        self.actor=Actor()
        self.reticle=Reticle()
        for k in ("eyes","actor","reticle"):
            m=getattr(self,k);m.load_state_dict(ck[k]);m.eval().requires_grad_(False)
        self.calibration={k:ck[k] for k in ("alpha","bias","cut")}
        self.task=task
        self.blind=blind
        self.reset()
    def reset(self):
        self.prev=None
        self.last=""
        self.jam=self.rep=self.calls=0
        self.rng=np.random.default_rng(28491)
    @torch.no_grad()
    def decide(self,s,obs):
        p=self.prev or s
        prev=self.last
        if prev in ("roam","advance","pursue","touch","run","collect","under"):
            self.jam=self.jam+1 if math.hypot(p["x"]-s["x"],p["z"]-s["z"])<.27 else 0
        elif prev in ("pivot","back"):self.jam=0
        picked=s["log"]>p["log"]
        kind=int(self.task in ("hunt","eat"))
        frame=torch.from_numpy(obs["pov"][None].copy())
        v=vision_features(self.eyes(frame),self.reticle(frame),self.calibration,kind)[0].numpy()
        if self.blind:v=np.zeros(5)
        x=feature(self.task,v,flags(s),prev,self.jam,self.rep,picked,s["pitch"],self.rng.random())
        logits=self.actor(torch.tensor([x],dtype=torch.float32))[0]
        self.calls+=1
        legal=[k not in MACRO_INDEX or obs["mask"][MACRO_INDEX[k]] for k in OPTIONS]
        a=OPTIONS[int(logits.masked_fill(~torch.tensor(legal),-torch.inf).argmax())]
        self.rep=self.rep+1 if prev==a else 1
        self.last=a
        self.prev=s.copy()
        self.v=v
        return a
    def expand(self,a,s):
        # Each option is an open-loop motor primitive. No item, health or task checks here.
        pitch=s["pitch"]
        _,_,dx,dy,_=self.v
        yaw=math.degrees(math.atan(dx*.7002))
        tilt=math.degrees(math.atan(dy*.7002))
        def cam(dp,dh=0,**kw):return dict(camera=np.array([dp/8,dh/8],np.float32),**kw)
        if a=="pivot":return [cam(3-pitch,self.rng.uniform(65,145))]
        if a in ("run","roam"):
            return [cam(4-pitch,self.rng.uniform(-7,7),forward=1,jump=1,sprint=1)]
        if a=="align":return [cam(tilt,yaw)]
        if a=="advance":return [cam(-pitch*.77+tilt*.6,yaw,forward=1,jump=1)]
        if a=="collect":return [cam(-pitch,forward=1)]
        if a=="under":return [cam(-pitch,forward=1,sneak=1)]
        if a in ("fell","low","above"):
            dp={"fell":0,"low":54-pitch,"above":-89-pitch}[a]
            return [cam(dp)]+[dict(attack=1)]*9+[{}]
        if a=="track":return [cam(tilt,yaw)]
        if a=="pursue":return [cam(tilt,yaw,jump=1,forward=1,sprint=1)]
        if a=="touch":return [cam(tilt,yaw,forward=1,attack=1)]
        if a=="strike":return [cam(tilt,yaw),dict(attack=1)]
        if a=="bore":
            dh=round(s["yaw"]/90)*90-s["yaw"]
            return [cam(23-pitch,dh)]+[dict(attack=1,forward=1)]*4+[cam(-19-23)]+[dict(attack=1,forward=1)]*4
        if a=="place_table":
            return [cam(51-pitch,0 if self.rep==1 else 86),{"place":"crafting_table"},{}]
        return expand(a,s,8)
