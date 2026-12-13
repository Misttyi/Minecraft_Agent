"""Spatial BC with a separate estimate of reachable trunk contact."""
import torch
from torch import nn
from torch.nn import functional as F

from mc_rl.phase31_bc import LocalBC


class ContactBC(LocalBC):
    def __init__(self):
        super().__init__()
        self.contact=nn.Sequential(nn.Linear(32*2+16,32),nn.SiLU(),nn.Linear(32,1))

    def predict(self,pov,route,mask):
        rgb=pov.float().permute(0,3,1,2)/255
        detail=rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
        feat=self.body(torch.cat((rgb,detail*3),1))
        fields=self.maps(feat)
        grid=fields[torch.arange(len(route)),route]
        spatial=F.max_pool2d(grid[:,None],4).flatten(1)
        context=(feat.flatten(2)*grid.flatten(1).softmax(1)[:,None]).sum(2)
        inputs=torch.cat((context,spatial,F.one_hot(route,3).float()),1)
        logits=self.actions(inputs).masked_fill(~mask,-1e6)
        patch=torch.cat([feat[:,:,15:17,15:17].mean((2,3)),feat[:,:,11:21,11:21].mean((2,3)),
                         F.avg_pool2d(fields[:,:1,8:24,8:24],4).flatten(1)],1)
        return logits,fields,self.contact(patch).flatten()

    def forward(self,pov,route,mask):
        return self.predict(pov,route,mask)[:2]
