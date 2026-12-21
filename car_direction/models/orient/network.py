"""PyTorch single-image path for the OriAny V2 VGGT checkpoint.

Each car is an independent reference frame (S=1). The target-view and depth,
tracking and camera regression heads are not used by the orientation logits.
Only the last camera token from each final attention stream is needed.
"""
from math import isqrt
import torch
from torch import nn
import torch.nn.functional as F


def rotary_grid(h,w,device,dtype):
    # The 64-d head is split into 32 vertical and 32 horizontal channels.
    y,x = torch.meshgrid(torch.arange(h,device=device)+1,torch.arange(w,device=device)+1,
                         indexing='ij')
    freq = 100 ** (-torch.arange(16,device=device,dtype=torch.float32)/16)
    coords = torch.stack([y.flatten(),x.flatten()],1)
    coords = F.pad(coords,(0,0,5,0))  # camera + four register tokens
    phase = (coords[...,None]*freq).to(dtype).repeat(1,1,2)
    return phase.cos(), phase.sin()


def rotate(z, grid):
    v = z.unflatten(-1,(2,32))
    a,b = v.chunk(2,dim=-1)
    return (v*grid[0] + torch.cat((-b,a),dim=-1)*grid[1]).flatten(-2)


class Attention(nn.Module):
    def __init__(self,with_rope):
        super().__init__()
        self.qkv = nn.Linear(1024,3072)
        self.proj = nn.Linear(1024,1024)
        if with_rope:
            self.q_norm = nn.LayerNorm(64)
            self.k_norm = nn.LayerNorm(64)

    def forward(self,x,grid):
        b,n,d = x.shape
        q,k,v = self.qkv(x).view(b,n,3,16,64).permute(2,0,3,1,4).unbind(0)
        if grid is not None:
            q = rotate(self.q_norm(q).to(v.dtype),grid)
            k = rotate(self.k_norm(k).to(v.dtype),grid)
        y = F.scaled_dot_product_attention(q,k,v)
        return self.proj(y.transpose(1,2).reshape(b,n,d))


class Block(nn.Module):
    def __init__(self,with_rope):
        super().__init__()
        eps = 1e-5 if with_rope else 1e-6
        self.norm1 = nn.LayerNorm(1024,eps=eps)
        self.norm2 = nn.LayerNorm(1024,eps=eps)
        self.attn = Attention(with_rope)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(1024,4096)
        self.mlp.fc2 = nn.Linear(4096,1024)
        self.ls1 = nn.Module()
        self.ls2 = nn.Module()
        self.ls1.gamma = nn.Parameter(torch.empty(1024))
        self.ls2.gamma = nn.Parameter(torch.empty(1024))

    def forward(self,x,grid=None):
        x = x + self.ls1.gamma*self.attn(self.norm1(x),grid)
        return x + self.ls2.gamma*self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


def blocks(with_rope):
    return nn.ModuleList(Block(with_rope) for _ in range(24))


class VisualTower(nn.Module):
    def __init__(self,num_pos):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1,1,1024))
        self.register_tokens = nn.Parameter(torch.empty(1,4,1024))
        self.pos_embed = nn.Parameter(torch.empty(1,num_pos,1024))
        self.mask_token = nn.Parameter(torch.empty(1,1024))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3,1024,14,stride=14)
        self.blocks = blocks(False)
        self.norm = nn.LayerNorm(1024,eps=1e-6)

    def forward(self,img):
        z = self.patch_embed.proj(img)
        b,_,h,w = z.shape
        grid = rotary_grid(h,w,z.device,z.dtype)
        pos = self.pos_embed
        size = isqrt(pos.shape[1]-1)
        if size*size != pos.shape[1]-1:
            raise ValueError('Invalid position grid')
        if (size,size) != (h,w):
            patch = pos[:,1:].transpose(1,2).reshape(1,1024,size,size)
            patch = F.interpolate(patch.float(),(h,w),mode='bicubic',antialias=True)
            pos = torch.cat((pos[:,:1],patch.flatten(2).transpose(1,2)),dim=1)
        x = torch.cat((self.cls_token.expand(b,-1,-1)+pos[:,:1],
                       self.register_tokens.expand(b,-1,-1),
                       z.flatten(2).transpose(1,2)+pos[:,1:]),dim=1)
        for layer in self.blocks:
            x = layer(x)
        return self.norm(x[:,5:]),grid


class SingleView(nn.Module):
    def __init__(self,num_pos):
        super().__init__()
        self.vggt = nn.Module()
        agg = self.vggt.aggregator = nn.Module()
        agg.patch_embed = VisualTower(num_pos)
        agg.camera_token = nn.Parameter(torch.empty(1,2,1,1024))
        agg.register_token = nn.Parameter(torch.empty(1,2,4,1024))
        agg.frame_blocks = blocks(True)
        agg.global_blocks = blocks(True)
        self.ref_sampler = nn.Module()
        self.ref_sampler.net1 = nn.Sequential(nn.Linear(2048,900),nn.BatchNorm1d(900),nn.ReLU())
        self.ref_sampler.net2 = nn.Sequential(nn.Linear(900,900),nn.BatchNorm1d(900))

    def forward(self,img):
        agg = self.vggt.aggregator
        z,grid = agg.patch_embed(img)
        x = torch.cat([agg.camera_token[:,0].expand(len(z),-1,-1),
                       agg.register_token[:,0].expand(len(z),-1,-1),z],dim=1)
        for frame,shared in zip(agg.frame_blocks,agg.global_blocks):
            intermediate = frame(x,grid)
            x = shared(intermediate,grid)
        token = torch.cat([intermediate[:,0],x[:,0]],dim=-1)
        return self.ref_sampler.net2(self.ref_sampler.net1(token))
