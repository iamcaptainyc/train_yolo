"""Check a CFV feature against labeled examples. This is never another model vote."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cache import fingerprint, run_model
from inventory import HOME, read_original
from models.cfv.predictor import CFV


class ReferenceCheck:
    name = 'cfv_reference'

    def __init__(self,device,cfg,anchors,workers):
        self.encoder = CFV(device,cfg)
        self.device = device
        self.cfg = cfg
        self.workers = workers
        self.anchors = anchors
        items = [(car['id'],car['old']) for r in anchors for car in r['cars']]
        label_sig = hashlib.sha256(json.dumps(items).encode()).hexdigest()
        self.version = fingerprint([Path(__file__)],self.encoder.version+':'+label_sig)
        self.batch = cfg['batch']['cfv']

    @torch.inference_mode()
    def features(self,images):
        a = np.stack([cv2.resize(np.asarray(im),(224,224)) for im in images])
        t = torch.from_numpy(a).to(self.device).permute(0,3,1,2).float()/255
        x = self.encoder.engine.model.backbone.features(t).mean(dim=(2,3))
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite features')
        return x

    @torch.inference_mode()
    def load(self):
        self.encoder.load()
        file = HOME/'cache'/f'cars-reference-{self.version[:16]}.pt'
        if not file.exists():
            from cache import batch_views
            from concurrent.futures import ThreadPoolExecutor
            bank = []
            pairs = []
            def flush():
                if not pairs:
                    return
                bank.append(self.features([im for row in pairs for im in (row[0],row[2])]).cpu())
                pairs.clear()
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for start in range(0,len(self.anchors),self.workers*4):
                    for group in pool.map(batch_views,self.anchors[start:start+self.workers*4]):
                        for key,tri in group:
                            pairs.append(tri)
                            if len(pairs)>=self.batch:
                                flush()
            flush()
            features = torch.cat(bank).reshape(-1,2,768)
            part = file.with_suffix('.part')
            torch.save(dict(features=features,version=self.version),part)
            part.replace(file)
        saved = torch.load(file,weights_only=True,map_location='cpu')
        if saved['version']!=self.version:
            raise ValueError('Wrong reference cache')
        bank = saved['features'].to(self.device)
        self.mean = bank.mean(dim=(0,1))
        self.orig,self.mirror = F.normalize(bank-self.mean,dim=-1).unbind(1)
        self.classes = torch.tensor([c['old'] for r in self.anchors for c in r['cars']],device=self.device)
        self.groups = torch.tensor([i for i,r in enumerate(self.anchors) for c in r['cars']],device=self.device)
        if self.classes.numel()!=len(bank) or len(self.anchors)<13:
            raise ValueError('Incomplete car reference library')

    @torch.inference_mode()
    def predict(self,batch):
        raw = self.features([im for row in batch for im in (row[0],row[2])])
        a,b = F.normalize(raw.reshape(-1,2,768)-self.mean,dim=-1).unbind(1)
        sim = torch.maximum((a@self.orig.T + b@self.mirror.T)*0.5,
                            (a@self.mirror.T + b@self.orig.T)*0.5)
        # Keep the strongest match from each independent image, even in crowded traffic.
        ids = self.groups.expand(len(batch),-1)
        best = sim.new_full((len(batch),len(self.anchors)),-2.)
        best.scatter_reduce_(1,ids,sim,reduce='amax')
        best_score,indices = best.topk(13,dim=1)
        loc = torch.arange(sim.shape[1],device=self.device).expand(len(batch),-1)
        loc = torch.where(sim==best.gather(1,ids), loc, sim.shape[1])
        pick = torch.full_like(best, sim.shape[1],dtype=torch.long)
        pick.scatter_reduce_(1,ids,loc,reduce='amin')
        classes = self.classes[pick.gather(1,indices)]
        counts = F.one_hot(classes,num_classes=4).sum(1)
        votes,label = counts.max(dim=1)
        return [dict(cls=k,count=n,score=round(d,4)) for k,n,d in
                zip(label.tolist(),votes.tolist(),best_score.mean(1).tolist())]
