"""Frozen CFV adapter. Reuse the verified timm-to-torchvision converter in this project."""
from pathlib import Path

from cache import fingerprint
from inventory import ROOT, HOME
from vehicle_pose import CFVPredictor, CFV_SHA256


class CFV:
    name = 'cfv'

    def __init__(self, device, cfg):
        self.device = device
        self.batch = cfg['batch'][self.name]
        self.path = HOME/'weights/cfv/convnext-multi-weak.pth'
        self.version = fingerprint([self.path, ROOT/'vehicle_pose.py', HOME/'cache.py',Path(__file__)],
                                   'cfv-crops-v1')

    def load(self):
        self.engine = CFVPredictor(self.path,device=self.device,batch=self.batch*3)
        if self.engine.digest != CFV_SHA256:
            raise ValueError('Unrecognized CFV weights')

    def predict(self, batch):
        results = self.engine.predict([im for row in batch for im in row])
        return [results[i:i+3] for i in range(0,len(results),3)]
