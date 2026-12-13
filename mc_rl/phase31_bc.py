"""Small spatial conditional BC head. Inputs are RGB, route and legal macros."""
import torch
from torch import nn
from torch.nn import functional as F


class LocalBC(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        c=6
        for n,k,stride,dilation in [(16,3,1,1),(24,3,2,1),(32,3,1,1),
                                     (32,3,1,2),(32,3,1,2),(32,3,1,1)]:
            layers.extend((nn.Conv2d(c,n,k,stride,dilation,dilation=dilation,bias=False),
                           nn.BatchNorm2d(n),nn.SiLU()))
            c=n
        self.body=nn.Sequential(*layers)
        self.maps=nn.Conv2d(c,3,1)
        self.actions=nn.Sequential(nn.Linear(c+64+3,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,33))

    def forward(self,pov,route,mask):
        rgb=pov.float().permute(0,3,1,2)/255
        center=rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
        feat=self.body(torch.cat((rgb,center*3),1))
        fields=self.maps(feat)
        grid=fields[torch.arange(len(route)),route]
        spatial=F.max_pool2d(grid[:,None],4).flatten(1)
        context=(feat.flatten(2)*grid.flatten(1).softmax(1)[:,None]).sum(2)
        inputs=torch.cat((context,spatial,F.one_hot(route,3).float()),1)
        return self.actions(inputs).masked_fill(~mask,-1e6),fields
