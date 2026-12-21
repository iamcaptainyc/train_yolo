"""Offline OriAny V2 inference. Multi-view batches use independent references."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import torch

from inventory import HOME
from cache import fingerprint
from .network import SingleView

EXPECTED = '7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb'


class Orient:
    name = 'orient'

    def __init__(self,device,cfg):
        self.device = torch.device(device)
        self.path = HOME/'weights/orient/demo_ckpts/rotmod_realrotaug_best.pt'
        self.size = cfg['orient_size']
        self.beta = cfg['orient_beta']
        self.padding = cfg['orient_padding']
        if len(self.padding) != 3 or min(self.padding)<1 or self.beta<=0:
            raise ValueError('Expected three padding ratios >=1 and a positive inverse temperature')
        if self.size < 14 or self.size%14:
            raise ValueError('Orientation input must be a multiple of 14')
        # File integrity is checked before loading; never download from inside inference.
        with self.path.open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        if digest != EXPECTED:
            raise ValueError(f'Unexpected Orient weight hash {digest}')
        self.version = fingerprint([HOME/'cache.py',Path(__file__),Path(__file__).with_name('network.py')],
                                   f'ori-v2:{self.size}:{self.padding}:{self.beta}:{digest}')

    def load(self):
        weights = torch.load(self.path,map_location='cpu',weights_only=True,mmap=True)
        ref = {k:v for k,v in weights.items() if k.startswith(('vggt.aggregator.','ref_sampler.'))}
        with torch.device('meta'):
            m = SingleView(ref['vggt.aggregator.patch_embed.pos_embed'].shape[1])
        m.load_state_dict(ref,strict=True,assign=True)
        self.model = m.eval().to(self.device)
        self.mean = torch.tensor([0.485,0.456,0.406], device=self.device).view(1,3,1,1)
        self.std = torch.tensor([0.229,0.224,0.225], device=self.device).view(1,3,1,1)

    @torch.inference_mode()
    def logits(self,images):
        size = self.size
        a = np.stack([np.asarray(im.resize((size,size),Image.Resampling.BICUBIC)) for im in images])
        x = torch.from_numpy(a).to(self.device).permute(0,3,1,2).float()/255.
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type=='cuda'):
            z = self.model((x-self.mean)/self.std).float()
        if not torch.isfinite(z).all():
            raise ValueError('Non-finite output from OriAny')
        return z

    @staticmethod
    def pad(crop,ratio):
        size = round(max(crop.size)*ratio)
        square = Image.new('RGB',(size,size),(0,0,0))
        square.paste(crop,((size-crop.width)//2,(size-crop.height)//2))
        return square

    @torch.inference_mode()
    def predict(self,batch):
        # Retain the physical aspect ratio on all three views. The last is mirrored.
        images = [self.pad(row[idx],ratio) for row in batch
                  for idx,ratio in zip((0,0,2),self.padding)]
        logits = self.logits(images)[:,:360]
        deg,length = circular(logits,self.beta)
        return [dict(angles=angles,strength=concentrations)
                for angles,concentrations in zip(deg.view(-1,3).tolist(),length.view(-1,3).tolist())]


def circular(logits,beta):
    """First trigonometric moment: a 359°/1° mixture points to 0°, never 180°."""
    a = torch.deg2rad(torch.arange(360,device=logits.device,dtype=torch.float32))
    prob = (logits.float()*beta).softmax(-1)
    c = (prob*a.cos()).sum(-1)
    s = (prob*a.sin()).sum(-1)
    return torch.rad2deg(torch.atan2(s,c)).remainder(360),torch.hypot(s,c)
