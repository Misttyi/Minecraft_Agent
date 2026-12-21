"""Conditional movement PPO plus DAgger1.4 demonstration loss. No controller gradient."""
from presentation.d14_prepare import read, data, load_agent, SHA, file_sha
from mc_rl.ppo import compute_gae, ppo_loss
from mc_rl.agent3_actions import history
from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from copy import deepcopy

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/dapg/d14'
CFG=dict(lr=1e-5,critic_lr=3e-4,epochs=3,minibatch=128,rollout_steps=256,
         gamma=.99,lam=.95,clip=.15,ent=.002,bc=.5,decay=.995,bc_floor=.15,
         live_ratio=.1,kl=.015,seed=44014,weight=SHA,controller='agent3_final',
         commit='09c3f335633c2bf1dd145b0c99d22a75487a7eaf')

def load_candidate(path,task='survive_day'):
    agent=load_agent(task,sample_moves=True)
    cp=torch.load(path,map_location='cpu',weights_only=True)
    assert cp['init_sha256']==SHA
    agent.actor.load_state_dict(cp['model'])
    return agent

def stack(ctx):
    return tuple(torch.cat(xs).cuda() for xs in zip(*ctx))

class Learner:
    def __init__(self):
        torch.set_num_threads(3)
        torch.manual_seed(CFG['seed'])
        np.random.seed(CFG['seed'])
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert file_sha(ROOT/'runs/bc/agent3_final/bc.pt')==SHA
        self.sampler=load_agent('wood',sample_moves=True).actor
        self.net=deepcopy(self.sampler).cuda().eval()
        self.critic=nn.Sequential(nn.Linear(80,128),nn.Tanh(),nn.Linear(128,1)).cuda()
        self.opt=torch.optim.Adam([dict(params=self.net.parameters(),lr=CFG['lr']),
                                  dict(params=self.critic.parameters(),lr=CFG['critic_lr'])],eps=1e-5)
        self.buf=[]
        self.updates=0
        self.examples=torch.load(OUT/'examples.pt',map_location='cpu',weights_only=True)
        cache,index,z,r,a,roll,tr,k,m=self.examples
        self.groups=[torch.where(tr&t)[0] for t in (k&(r==0),k&(r==1),k&(r==2),
                      (a>=0)&roll,(a>=0)&(r==1),z==1,z==0)]
        assert all(len(g)>0 and tr[g].all() for g in self.groups)
        self.val_ids=torch.where(~tr&(a>=0))[0]
        self.counts={str(i):int((r[self.val_ids]==i).sum()) for i in (0,1)}
    @torch.no_grad()
    def check(self):
        cache,index,z,r,a,*_=self.examples
        ids=self.val_ids
        v=self.sampler(*data.pack(cache,index[ids],r[ids]))[0].argmax(-1)
        return {str(i):float((v==a[ids])[r[ids]==i].float().mean()) for i in (0,1)}
    def save_actor(self):
        return dict(model=self.net.state_dict(),updates=self.updates,init_sha256=SHA,
                    format='agent3_final.sample_moves.actor')
    def checkpoint(self):
        return dict(**self.save_actor(),critic=self.critic.state_dict(),optimizer=self.opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    def restore(self,cp):
        assert cp['init_sha256']==SHA
        self.net.load_state_dict(cp['model'])
        self.sampler.load_state_dict(cp['model'])
        self.critic.load_state_dict(cp['critic'])
        self.opt.load_state_dict(cp['optimizer'])
        self.updates=cp['updates']
        torch.set_rng_state(cp['cpu_rng'])
        torch.cuda.set_rng_state(cp['cuda_rng'])
        np.random.seed(CFG['seed']+self.updates)
    def forward(self,x):
        # Upstream align() creates a coordinate grid on the default device.
        # Native GRU supports backward in eval mode with dropout disabled.
        with torch.device('cuda'),torch.backends.cudnn.flags(enabled=False):
            return self.net(*x)
    def demo(self):
        cache,index,z,r,a,roll,tr,k,m=self.examples
        i=torch.cat([g[torch.randint(len(g),(n,))] for g,n in zip(self.groups,data.CFG['groups'])])
        x=tuple(v.cuda() for v in data.pack(cache,index[i],r[i]))
        logits,f,q=self.forward(x)
        y=a[i].cuda()
        ce=F.cross_entropy(logits,y,ignore_index=-1)
        known=(z[i]>=0).cuda()
        reach=F.binary_cross_entropy_with_logits(q[known],z[i].cuda()[known].float())
        mask=k[i].cuda()
        spatial=F.binary_cross_entropy_with_logits(f[mask],m[i].cuda()[mask],
            pos_weight=f.new_tensor([3.,24.,6.])[x[-1][mask],None,None])
        return ce+.35*reach+.25*spatial
    def update(self,next_x,dry=False):
        b=self.buf
        x=torch.as_tensor(np.stack([row['x'] for row in b]),device='cuda')
        with torch.no_grad():
            v=self.critic(x).flatten().cpu().numpy()
            last=0. if next_x is None else float(self.critic(torch.as_tensor(next_x,device='cuda')))
        adv,ret=compute_gae([r['reward'] for r in b],v,[r['done'] for r in b],last,CFG['gamma'],CFG['lam'])
        adv,ret=[torch.as_tensor(o,device='cuda') for o in (adv,ret)]
        coef=max(CFG['bc_floor'],CFG['bc']*CFG['decay']**self.updates)
        n=sum(r['sample'].actor_eligible for r in b)
        used=sum(r['label']>=0 for r in b)
        stats=[]
        early=False
        err=0.
        # Check all behavior probabilities before taking any gradient step.
        with torch.no_grad():
            eligible=[r['sample'] for r in b if r['sample'].actor_eligible]
            if eligible:
                logits,mask,act,lp=self.replay(eligible)
                logp=torch.distributions.Categorical(logits=logits.masked_fill(~mask,-torch.inf)).log_prob(act)
                err=float((logp-lp).abs().max())
                assert err<1e-4,err
        for epoch in range(1 if dry else CFG['epochs']):
            for chunk in np.array_split(np.random.permutation(len(b)),int(np.ceil(len(b)/CFG['minibatch']))):
                self.opt.zero_grad(set_to_none=True)
                ids=[int(i) for i in chunk if b[i]['sample'].actor_eligible]
                vals=self.critic(x[chunk]).flatten()
                vf=F.mse_loss(vals,ret[chunk])
                loss=.5*vf
                info=dict(pg_loss=0.,entropy=0.,approx_kl=0.,clip_frac=0.)
                if ids:
                    logits,mask,act,lp=self.replay([b[i]['sample'] for i in ids])
                    pg,info=ppo_loss(logits,torch.zeros_like(lp),mask,act,lp,adv[ids],ret[ids],
                        torch.full_like(act,-1),CFG['clip'],0.,CFG['ent'],0.)
                    if info['approx_kl']>1.5*CFG['kl']:
                        early=True
                        break
                    loss=loss+pg
                bc=self.demo()
                loss=loss+coef*bc
                labels=[b[i] for i in chunk if b[i]['label']>=0]
                live=0.
                if labels:
                    # Auxiliary supervision on raw temporal logits, never broaden the PPO support.
                    z=self.forward(stack([r['context'] for r in labels]))[0]
                    live=F.cross_entropy(z,torch.tensor([r['label'] for r in labels],device='cuda'))
                    loss=loss+coef*CFG['live_ratio']*live
                assert torch.isfinite(loss)
                loss.backward()
                for net in (self.net,self.critic):
                    nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
                if not dry:self.opt.step()
                info.update(bc_loss=float(bc.detach()),vf_loss=float(vf.detach()),loss=float(loss.detach()),
                            live_bc_loss=float(live.detach()) if labels else 0.)
                stats.append(info)
            if early:break
        assert stats
        if not dry:self.updates+=1
        self.sampler.load_state_dict(self.net.state_dict())
        out={k:float(np.mean([row.get(k,0.) for row in stats])) for k in stats[0]}
        out.update(update=self.updates,network_steps=n,ctrl=len(b)-n,bc_coef=coef,wood_used=used,
                   approach_reward=sum(r['approach'] for r in b),early_stop=early,logp_err=err,
                   optimizer_steps=0 if dry else len(stats))
        b.clear()
        return out
    def replay(self,records):
        raw=self.forward(stack([r.context for r in records]))[0]
        bias=torch.zeros_like(raw)
        bias[range(len(records)),[r.proposed for r in records]]=2.
        mask=torch.stack([r.support for r in records]).cuda()
        act=torch.tensor([r.action for r in records],device='cuda')
        assert mask.gather(1,act[:,None]).all()
        return raw*.25+bias,mask,act,torch.tensor([r.old_logp for r in records],device='cuda')
