"""Training-only teacher labels and supervised initialization of the residual head."""
from common import *
from student import *
import torch.nn.functional as F
from math import sin,cos,radians,tan
def make_labels(row):
    label=np.zeros((16,16),dtype=np.float32)
    yaw,pitch=map(radians,[row["yaw"],row["pitch"]])
    ys,xs=np.mgrid[:16,:16]*4
    f=32/tan(radians(35))
    for x,y,z in row["logs"]:
        y-=1.62
        front=z*cos(yaw)-x*sin(yaw)
        d=front*cos(pitch)-y*sin(pitch)
        if d<.35:continue
        right=-x*cos(yaw)-z*sin(yaw)
        up=front*sin(pitch)+y*cos(pitch)
        u,v=32+f*right/d,32-f*up/d
        label[(abs(xs-u)<f*.39/d)&(abs(ys-v)<f*.42/d)]=1
    label[8,8]=float(row["ray"].get("type")=="log")
    return label
def vision(model):
    x=[];y=[];groups=[]
    for p in sorted((D/"demo").glob("*.json")):
        r=read(p)
        guard(r["seed"],"demo")
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as data:
            x.extend(data["images"])
        for row in r["rows"]:
            y.append(make_labels(row));groups.append(r["seed"])
    x,y=torch.tensor(np.stack(x)),torch.tensor(np.stack(y))
    train=torch.where(torch.tensor(groups)%4!=3)[0]
    val=torch.where(torch.tensor(groups)%4==3)[0]
    pos=train[y[train].sum((1,2))>0]
    assert len(pos)>20 and len(val)>0
    model.requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=-1
    results=[]
    for epoch in range(24):
        order=torch.cat([train,pos,pos])
        for b in order[torch.randperm(len(order))].split(64):
            imgs=x[b].float()
            imgs=(imgs*torch.empty(len(b),1,1,1).uniform_(.72,1.15)+torch.randn(len(b),1,1,3)*4).clamp(0,255)
            gt=y[b]
            if np.random.rand()<.5:
                imgs=imgs.flip(2);gt=gt.flip(2)
            pred=model(imgs)
            weight=1+gt*3
            weight[:,8,8]*=22
            loss=F.binary_cross_entropy_with_logits(pred,gt,weight=weight)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            out=torch.cat([model(x[b]).sigmoid() for b in val.split(64)])
            g=y[val]
            hit=out>.6
            iou=float((hit*g).sum()/((hit.float()+g)>0).sum().clamp_min(1))
            tp=float((hit[:,8,8]*g[:,8,8]).sum())
            f1=2*tp/max(float(hit[:,8,8].sum()+g[:,8,8].sum()),1)
            results.append(dict(epoch=epoch+1,iou=iou,f1=f1))
            if iou+.4*f1>best:
                best=iou+.4*f1
                chosen=results[-1]
                torch.save(model.state_dict(),D/"vision.pt")
    model.load_state_dict(torch.load(D/"vision.pt",weights_only=True))
    model.requires_grad_(False)
    write("vision.json",dict(history=results,selected=chosen,train=len(train),validation=len(val)))
    return model
def target(x):
    # Generate action labels only in offline supervision and during on-policy DAPG.
    data=x[:,:len(NAMES)]
    (time_,air,danger,sky,pitch,depth,mat,seal,still,turn,hits,jams,digs,miss,placed,logs,
      planks,sticks,table,near,pick,sword,equip,coal,torch_,meat,hungry,held,moving,hit,pickup)=data.T
    task=x[:,len(NAMES):-5].argmax(1)
    day,explore,wood,craft,tools,hunt,eat,shelter,night,light=[task==i for i in range(10)]
    center,left,right,above,below=x[:,-5:].T
    label=torch.full_like(task,MACRO_INDEX["forward_jump"])
    def set_(cond,name):label[cond]=MACRO_INDEX[name]
    set_(moving>.5,"forward")
    set_((jams>.4)&(jams<1.5),"forward_jump")
    set_((jams>=1.5)&(turn<.2),"turn_left_big")
    set_((jams>=1.5)&(turn>=.2),"forward_jump")
    set_((still>.5)&(turn<.2)&(jams<1.5),"turn_right_big")
    set_((pitch.abs()>.25)&(air<.3),"look_level")
    seek=wood|craft|tools|day|night|light
    set_(seek&(right>.68)&(right>=left)&(turn<.65),"turn_right")
    set_(seek&(left>.68)&(left>right)&(turn<.65),"turn_left")
    set_(seek&(above>.72)&(pitch>-.78)&(above>left)&(above>right),"look_up")
    set_(seek&(below>.76)&(pitch<.36)&(below>left)&(below>right),"look_down")
    set_(seek&(center>.56)&(hits<.8),"chop")
    set_(seek&((hits>=.8)|(turn>=.65)),"forward_jump")
    set_(seek&(pickup>.5)&(pitch>-.8),"look_up")
    set_((hunt|eat)&(still>.2),"attack")
    set_(eat&(meat>.5)&(hungry<.5),"sprint_jump")
    set_(eat&(meat>.5)&(hungry>.5)&(held<.5),"equip_meat")
    set_(eat&(meat>.5)&(hungry>.5)&(held>.5),"eat")
    want=craft|tools|light|day|night
    enough=(logs>.9)|((logs>.2)&(time_>.18))|(planks>.1)|(table>.5)
    set_(want&enough&(logs>.2),"craft_planks")
    set_(want&(planks>.58)&(placed<.5)&(table<.5),"craft_table")
    set_(want&(planks>.25)&(sticks<.2)&((placed>.5)|(table>.5)),"craft_stick")
    set_(want&(table>.5),"place_table")
    set_((light|tools)&(near>.5)&(planks>.42)&(sticks>.8)&(pick<.5),"craft_pickaxe")
    set_(tools&(near>.5)&(planks>.25)&(sticks>.3)&(sword<.5),"craft_sword")
    set_(tools&(sword>.5)&(equip<.5),"equip_sword")
    set_(light&(pick>.5),"dig_down")
    set_(light&(coal>.5)&(sticks>.3),"craft_torch")
    set_(light&(torch_>.5),"place_torch")
    build=shelter|((day|night)&((time_>.49)|(danger>.45)|(digs>.1)|(placed>.5)))
    set_(build,"dig_down")
    set_(build&(miss>1.3)&(depth<.25),"forward_jump")
    set_(build&(depth>.87)&(mat<.5),"use")
    set_(build&(mat>.5)&((depth>.87)|((depth>.58)&(miss>.6))),"seal_above")
    set_(build&(seal>.5)&(depth>.55)&(sky<.5),"sneak")
    set_(air>.37,"forward_jump")
    return label

def augmented(n):
    u=lambda:torch.rand(n)
    b=lambda p:(u()<p).float()
    cat=lambda k:torch.randint(k,(n,)).float()
    task=torch.multinomial(torch.tensor([5.,1.,3.,1.,1.,1.,1.,2.,3.,1.]),n,True)
    time_=u()*2
    empty=b(.68)
    pit=b(.53)
    depth=cat(5)*pit/3
    mat=cat(3)*b(.8)
    digs=(depth+cat(6)/3)*pit
    missed=cat(8)*pit/4
    sealed=b(.35)*(depth>.5).float()
    pitch=(u()*2-1)*b(.6)
    x=torch.stack([time_,b(.08)*u()*2,b(.3)*u(),b(.68),pitch,depth,mat,sealed,
       cat(13)/6,cat(5)/3*b(.36),cat(4)/2*b(.26),cat(6)/2*b(.36),digs,missed,b(.2),
       cat(7)/3*(1-empty),cat(13)/6*b(.3),cat(5)/2*b(.28),b(.14),b(.21),b(.2),b(.2),b(.2),b(.08),b(.09),
       b(.14),b(.3)*2,b(.13),b(.4),b(.23),b(.08)],1)
    rows=torch.rand(n,5)**3
    clean=b(.35)
    rows*=1-.9*clean[:,None]
    rows[torch.arange(n),cat(5).long()]=u()**.6
    # Enrich ordinary outdoor walks, fresh resource pickups and progressing shafts.
    idx=torch.arange(n//2)
    x[idx,6:8]=0
    x[idx,12:28]=0
    x[idx,30]=0
    x[idx,5]=0
    x[idx,0]*=.26
    x[idx,1:3]=0
    x[idx,4]*=.5
    x[idx,9]=cat(4)[idx]*b(.4)[idx]/3
    x[idx,10]=cat(3)[idx]*b(.25)[idx]/2
    idx=torch.arange(n//2,3*n//4)
    x[idx,0]=u()[idx]*1.6+.4
    x[idx,1:3]=0
    x[idx,6]=torch.minimum(depth[idx]*3,b(.88)[idx]*2)
    x[idx,7]=b(.5)[idx]*(depth[idx]>.5).float()
    x[idx,4]=torch.where(depth[idx]>0,torch.ones_like(depth[idx]),pitch[idx])
    x[idx,8]=2
    x[idx,9:12]=0
    x[idx,15:28]*=b(.2)[idx,None]
    x[idx,28:]=0
    task[idx]=torch.tensor([0,7,8])[cat(3)[idx].long()]
    return torch.cat([x.clamp(-1,2),F.one_hot(task,10).float(),rows],1)
def fit():
    assert not (D/"freeze.json").exists()
    assert sha(OLD/"weights/best.pt")==read(OLD/"manifest.json")["sha256"]
    from mc_rl.models import load_checkpoint
    base,_=load_checkpoint(OLD/"weights/best.pt","cpu")
    model=Learner(base.config())
    model.base.load_state_dict(base.state_dict())
    val=augmented(20000)
    y=target(val)
    opt=torch.optim.AdamW(model.head.actor.parameters(),lr=.003)
    scores=[]
    for epoch in range(32):
        x=augmented(32768)
        gold=target(x)
        for idx in torch.randperm(len(x)).split(512):
            batch=x[idx]
            logits=model.head.actor(batch)+torch.randn(len(idx),len(MACROS))*.45
            loss=F.cross_entropy(logits,gold[idx])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            score=(model.head.actor(val).argmax(-1)==y).float().mean().item()
        scores.append(score)
        if epoch%4==3:print(epoch,score,flush=True)
    dump(model,D/"head.pt")
    write("offline.json",dict(base=sha(OLD/"weights/best.pt"),epochs=32,samples=32*32768,validation=scores))
def finish():
    assert not (D/"freeze.json").exists()
    model=load(D/"head.pt")
    vision(model.detector)
    dump(model,D/"init.pt")
    print(read("vision.json")["selected"])
if __name__=="__main__":
    torch.manual_seed(67923)
    np.random.seed(67923)
    torch.set_num_threads(4)
    if sys.argv[1]=="fit":fit()
    elif sys.argv[1]=="finish":finish()

