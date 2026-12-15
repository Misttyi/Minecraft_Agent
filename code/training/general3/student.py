"""Standard-observation student. No teacher, world seed or task tracker is passed to the actor."""
import math
from collections import Counter
import numpy as np
import torch
from torch import nn
from mc_rl.agents import MacroAgent
from mc_rl.features import vectorize,pov_array
from mc_rl.models import ActorCritic
from mc_rl.macros import MACROS,MACRO_INDEX,action_mask,expand
from mc_rl.tasks import TASKS,TASK_INDEX
TASK_NAMES="survive_day explore wood craft tools hunt eat shelter nightfall torch".split()
NAMES="time air danger sky pitch depth material sealed still turns hits jams digs missed placed logs planks stick table near pick sword equipped coal torch meat hungry foodheld moving hit pickup".split()
DIM=len(NAMES)+len(TASK_NAMES)+5
class Memory:
    def __init__(self):
        self.prev=None
        self.last=None
        self.turns=self.hits=self.jams=self.digs=self.missed=self.placed=self.pickup=0
        self.anchor=None
        self.air=[]
    def describe(self,s,task):
        p=self.prev or s
        a=self.last or ""
        motion=math.hypot(s["x"]-p["x"],s["z"]-p["z"])
        self.turns=self.turns+1 if a.startswith("turn_") else 0
        self.hits=self.hits+1 if a=="chop" else 0
        if a in ("forward","forward_jump","sprint_jump","back"):
            self.jams=self.jams+1 if motion<.28 else 0
        self.placed=max(self.placed,int(s["crafting_table"]<p["crafting_table"] and a=="place_table"))
        self.pickup=int(s["log"]>p["log"])
        if a=="dig_down":
            if self.anchor is None:self.anchor=p["x"],p["y"],p["z"]
            self.digs+=1
            self.missed=self.missed+1 if s["y"]>p["y"]-.25 else 0
        if self.anchor and math.hypot(s["x"]-self.anchor[0],s["z"]-self.anchor[2])>1.5:
            self.anchor=None
            self.digs=self.missed=0
        depth=0 if self.anchor is None else self.anchor[1]-s["y"]
        self.prev=s.copy()
        self.air=(self.air+[s["air"]])[-10:]
        x=[s["ticks"]/12000,(300-min(self.air))/16,(20-s["life"])/8,s["sky"],s["pitch"]/90,
           depth/3,s["dirt"]+s["cobblestone"],s["sealed"],s["stuck"]/6,self.turns/3,self.hits/2,
           self.jams/2,self.digs/3,self.missed/4,self.placed,s["log"]/3,s["planks"]/6,s["stick"]/2,
           s["crafting_table"],s["table_near"],s["wooden_pickaxe"],s["wooden_sword"],
           float(s["hand"]=="wooden_sword"),s["coal"],s["torch"],s["meat"],20-s["food"],
           float(s["hand"] in ("beef","porkchop","chicken","mutton","rabbit")),
           float(motion>.2),float(a=="chop"),self.pickup]
        return np.clip(np.array(x+[float(task==t) for t in TASK_NAMES],dtype=np.float32),-1,2)
class Bark(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,24,3,stride=2,padding=1),
             nn.ReLU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),
             nn.ReLU(),nn.Conv2d(32,1,1))
    def forward(self,images):
        return self.net(images.permute(0,3,1,2).float()/127.5-1)[:,0]
    def signals(self,images):
        p=self(images).sigmoid()
        return torch.stack([p[:,7:10,7:10].amax((1,2)),p[:,5:11,:7].amax((1,2)),
          p[:,5:11,10:].amax((1,2)),p[:,1:7,6:11].amax((1,2)),p[:,10:14,6:11].amax((1,2))],1)
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(DIM,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,len(MACROS)))
        self.value=nn.Sequential(nn.Linear(DIM,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,x,prior,mask):
        logits=self.actor(x)+.4*prior
        return logits.masked_fill(~mask,-1e8),self.value(x).flatten()
class Learner(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.base=ActorCritic(**config)
        self.detector=Bark()
        self.head=Head()
        self.base.requires_grad_(False)
        self.detector.requires_grad_(False)
    def encode(self,x,vec,image):
        prior=self.base(dict(vec=vec,pov=image))[0]
        prior=(prior-prior.mean(1,keepdim=True))/prior.std(1,keepdim=True).clamp_min(.1)
        return torch.cat([x,self.detector.signals(image)],1),prior.clamp(-3,3)
    def forward(self,x,vec,image,mask):
        feat,prior=self.encode(x,vec,image)
        return (*self.head(feat,prior,mask),feat,prior)
def load(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    model=Learner(data["base_config"])
    model.load_state_dict(data["state"])
    return model.eval()
def dump(model,path):
    torch.save({"base_config":model.base.config(),"state":model.state_dict()},path)
def macro(name,s):
    steps=expand(name,s,8)
    if name=="forward_jump":
        return [{"forward":1,"jump":1,"camera":np.array([-s["pitch"]/8,0],np.float32)}]
    if name=="sneak":return [{"sneak":1}]*5
    # Repurpose the otherwise unused use slot for a single wall-mining swing.
    if name=="use":
        yaw=round(s["yaw"]/90)*90+90-s["yaw"]
        return ([{"camera":np.array([(-25.-s["pitch"])/8,yaw/8],np.float32),"sneak":1}]+
                [{"attack":1,"sneak":1}]*6+[{"sneak":1,"forward":1}])
    if name=="chop":return [{"attack":1}]*9
    if name=="dig_down":
        lead=steps[:-6]
        return lead+[{"camera":np.array([(89.-s["pitch"])/8,0],np.float32),"sneak":1,"attack":1},
                     {"attack":1,"sneak":1},{"attack":1,"sneak":1}]
    if name=="seal_above":
        yaw=round(s["yaw"]/90)*90+90-s["yaw"]
        steps[0]["camera"]=np.array([(-53.-s["pitch"])/8,yaw/8],np.float32)
    return steps
class Student(MacroAgent):
    def __init__(self,model,task="survive_day",random=False):
        self.task=task
        self.model=model
        self.random=random
        super().__init__(task)
    def reset(self):
        super().reset()
        self.history=Memory()
        self.rng=np.random.default_rng(7855)
        self.calls=0
    @torch.no_grad()
    def decide(self,s,obs,sample=False):
        x=self.history.describe(s,self.task)
        mask=obs["mask"]
        if self.random:
            action=int(self.rng.choice(np.flatnonzero(mask)))
        else:
            logits,v,feat,prior=self.model(*[torch.as_tensor(t[None]) for t in (x,obs["vec"],obs["pov"],mask)])
            self.calls+=1
            dist=torch.distributions.Categorical(logits=logits)
            action=int(dist.sample().item() if sample else logits.argmax().item())
            self.record=(feat[0].numpy(),prior[0].numpy(),mask,action,dist.logits[0,action].item(),v.item())
        self.history.last=MACROS[action]
        return MACROS[action]
    def choose(self,observation,state):
        return self.decide(state,dict(vec=vectorize(state,self.task_index,len(TASKS)),
                        pov=pov_array(observation,64),mask=action_mask(state)))
    def _emit(self,steps,repeat):
        actual=macro(self.pending,self.prev_state)
        self.mem.ticks+=8*(len(actual)-len(steps))
        return super()._emit(actual,repeat)

