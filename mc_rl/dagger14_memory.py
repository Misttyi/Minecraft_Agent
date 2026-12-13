"""DAgger1.4. Causal motion compensation, temporal action BC and contact."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from mc_rl.phase32_bc import ContactBC
from mc_rl.phase32_final import SHA, ROOT32, file_sha

WINDOW=4


def encoder():
    if file_sha(ROOT32/"bc.pt")!=SHA:
        raise ValueError("DAgger1.3 spatial dependency")
    model=ContactBC()
    model.load_state_dict(torch.load(ROOT32/"bc.pt",map_location="cpu",weights_only=True)["model"])
    return model.eval().requires_grad_(False)


def pose(s):
    pos=s.get("pos") or (s["x"],s["y"],s["z"])
    return [s["yaw"] or 0,s["pitch"] or 0,*pos,s["log"],s["meat"],s["coal"]]


@torch.no_grad()
def describe(net,pov):
    b=len(pov)
    rgb=pov.float().permute(0,3,1,2)/255
    f=net.body(torch.cat([rgb,3*(rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False))],1))
    fields=net.maps(f)
    context=fields.flatten(2).softmax(-1)@f.flatten(2).transpose(1,2)
    inputs=torch.cat([context,F.max_pool2d(fields,4).flatten(2),
                      torch.eye(3)[None].expand(b,-1,-1)],2)
    act=net.actions(inputs)
    hit=net.contact(torch.cat([f[:,:,15:17,15:17].mean((2,3)),f[:,:,11:21,11:21].mean((2,3)),
                     F.avg_pool2d(fields[:,:1,8:24,8:24],4).flatten(1)],1))
    return fields,act,hit


def basis(angles):
    yaw,pitch=angles.unbind(-1)
    one=torch.ones_like(yaw)
    right=torch.stack([yaw.cos(),one*0,yaw.sin()],-1)
    forward=torch.stack([-yaw.sin()*pitch.cos(),-pitch.sin(),yaw.cos()*pitch.cos()],-1)
    down=torch.cross(right,forward,dim=-1)
    return torch.stack([-right,down,forward],-2)


def align(grid,positions):
    # Rotate current viewing rays back into each past camera. Translation
    # and occlusion are uncertain and reduce the weight of older evidence.
    b,n,h,w=grid.shape
    rotation=basis(positions[:,:,:2]*(math.pi/180))
    uv=(torch.arange(32)-15.5)/7.46
    y,x=torch.meshgrid(uv,uv,indexing="ij")
    rays=torch.stack([x,y,torch.ones_like(x)],2).reshape(1,1,-1,3)
    xyz=rays@(rotation[:,-1:]@rotation[:,:n].transpose(-2,-1))
    xy=(xyz[...,:2]/xyz[...,2:].clamp_min(.001))*(7.46/16)
    seen=(xyz[...,2]>.01)&(xy.abs().amax(-1)<.99)
    old=F.grid_sample(grid.reshape(-1,1,h,w),xy.reshape(-1,h,w,2),
                      align_corners=False).reshape(b,n,h,w)
    return old,seen.view(b,n,h,w)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(64+33+33+7+3+1,48,batch_first=True)
        self.bc=nn.Sequential(nn.Dropout(.25),nn.Linear(48,33))
        self.touch=nn.Linear(48,1)
        self.fuse=nn.Sequential(nn.Conv2d(7,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,1,1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self,maps,acts,hits,poses,previous,valid,route):
        b,n=previous.shape
        delta=poses-poses[:,-1:]
        movement=delta[:,:,2:5].norm(dim=2)
        now=maps[:,-1:]
        past,visible=align(maps[:,:-1],poses)
        # Do not carry appearance through a resource gain.
        reliable=valid[:,:-1] & (delta[:,:-1,5:].abs().sum(2)==0)
        weight=(reliable*torch.exp(-movement[:,:-1]/1.3))[:,:,None,None]*visible
        history=(past-now).clamp(-5,5)*weight
        residual=self.fuse(torch.cat([now.clamp(-6,6)/3,history/3,weight],1))
        field=(now+2*torch.tanh(residual))[:,0]
        turns=((delta[:,:,:2]+180)%360-180)/45
        motion=torch.cat([turns,movement[:,:,None],delta[:,:,3:4],delta[:,:,5:]],2)
        tokens=torch.cat([F.max_pool2d(maps,4).flatten(2).clamp(-5,5)/4,
                          acts.softmax(2),F.one_hot(previous,33).float(),
                          motion.clamp(-2,2),F.one_hot(route,3).float()[:,None].expand(-1,n,-1),
                          hits.clamp(-5,5)/4],2)
        hidden=self.gru(tokens*valid[:,:,None])[0][:,-1]
        return self.bc(hidden),field,self.touch(hidden).flatten()


def pack(cache,index,route):
    maps,acts,hits,poses,previous=cache
    valid=index>=0
    i=index.clamp_min(0)
    return (maps[i,route[:,None]],acts[i,route[:,None]],hits[i],poses[i],
            previous[i],valid,route)
