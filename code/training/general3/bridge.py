from common import *
from student import *
from supervise import augmented,target
import torch.nn.functional as F
def adapt(src,dest):
    torch.manual_seed(99201)
    model=load(D/src)
    model.detector.load_state_dict(torch.load(D/"bark.pt",weights_only=True))
    opt=torch.optim.AdamW(model.head.actor.parameters(),lr=.001)
    for epoch in range(10):
        x=augmented(32768)
        x[:4096,len(NAMES):len(NAMES)+10]=0
        x[:4096,len(NAMES)+7]=1
        x[:4096,5]=1
        x[:4096,6:8]=0
        x[:4096,1]=0
        labels=target(x)
        for b in torch.randperm(len(x)).split(512):
            loss=F.cross_entropy(model.head.actor(x[b])+torch.randn(len(b),len(MACROS))*.5,labels[b])
            opt.zero_grad();loss.backward();opt.step()
    dump(model,D/dest)
    return dict(init=sha(D/src),sha=sha(D/dest),vision=sha(D/"bark.pt"),offline=327680)
if __name__=="__main__":
    torch.set_num_threads(3)
    assert account()[:3]==(83144,94,0) and not (D/"freeze.json").exists()
    write("bridge.json",{k:adapt(k,v) for k,v in [("init.pt","control.pt"),("stage1.pt","bridge.pt")]})

