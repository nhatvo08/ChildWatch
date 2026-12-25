"""Spatial-temporal graph shared by the two actors. Input N,7,48,17,2."""
import torch
from torch import nn


def adjacency():
    a = torch.zeros(3,34,34)
    a[0] = torch.eye(34)
    bones = [(0,1),(0,2),(1,3),(2,4),(0,5),(0,6),(5,6),(5,7),(7,9),
             (6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
    for offset in (0,17):
        for i,j in bones:
            a[1,i+offset,j+offset] = a[1,j+offset,i+offset] = 1
        for extremity in (9,10,15,16):
            for target in (0,5,6,11,12):
                i,j = offset+extremity,17-offset+target
                a[2,i,j] = a[2,j,i] = 1
    return a / a.sum(1,keepdim=True).clamp_min(1)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.cout = cout
        self.spatial = nn.Conv2d(cin,3*cout,1,bias=False)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout,cout,(7,1),(stride,1),(3,0),bias=False),
            nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin,cout,1,(stride,1),bias=False), nn.BatchNorm2d(cout))

    def forward(self,x,a):
        n,_,t,_ = x.shape
        parts = self.spatial(x).reshape(n,3,self.cout*t,34)
        z = (parts @ a).sum(1).reshape(n,self.cout,t,34)
        return torch.relu(self.temporal(z) + self.skip(x))


class DyadGCNLite(nn.Module):
    classes = ("normal_play","fight_bullying")

    def __init__(self):
        super().__init__()
        self.register_buffer("graph",adjacency())
        channels = [7,64,64,128,128,256,256]
        self.blocks = nn.ModuleList(Block(a,b,2 if i in (2,4) else 1)
                                    for i,(a,b) in enumerate(zip(channels,channels[1:])))
        self.norm = nn.BatchNorm2d(7)
        self.head = nn.Sequential(nn.Dropout(.3),nn.Linear(256,2))

    def forward(self,x):
        x = self.norm(x.transpose(3,4).flatten(3))
        for block in self.blocks:
            x = block(x,self.graph)
        return self.head(x.mean((2,3)))
