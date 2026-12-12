"""Conditional spatial BC. Two action fields share RGB features, no entity inputs."""
import torch
from torch import nn
import torch.nn.functional as F


class ActionBC(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 3
        for n, stride in [(24, 1), (32, 2), (40, 1), (48, 2), (48, 1)]:
            layers.extend([nn.Conv2d(c, n, 3, stride, padding=1, bias=False),
                           nn.BatchNorm2d(n), nn.SiLU()])
            c = n
        self.rgb = nn.Sequential(*layers)
        self.field = nn.Conv2d(c, 2, 1)
        self.readout = nn.Sequential(nn.Linear(c+64+2, 64), nn.SiLU(),
                                     nn.Dropout(.25), nn.Linear(64, 33))

    def forward(self, pov, route, mask):
        f = self.rgb(pov.permute(0, 3, 1, 2).float()/127.5-1)
        maps = self.field(f)
        grid = maps[torch.arange(len(route)), route]
        context = (f.flatten(2)*grid.flatten(1).softmax(1)[:, None]).sum(2)
        spatial = F.max_pool2d(grid.unsqueeze(1), 2).flatten(1)
        logits = self.readout(torch.cat([context, spatial, F.one_hot(route, 2).float()], 1))
        return logits.masked_fill(~mask, -1e6), maps
