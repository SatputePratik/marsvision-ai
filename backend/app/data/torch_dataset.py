import numpy as np, torch
from torch.utils.data import Dataset
from app.data.ai4mars import prepare_row
class AI4MarsDataset(Dataset):
    def __init__(self,ds,image_size=320,augment=False):
        self.ds=ds; self.image_size=image_size; self.augment=augment
        self.mean=np.array([.485,.456,.406],np.float32); self.std=np.array([.229,.224,.225],np.float32)
    def __len__(self): return len(self.ds)
    def __getitem__(self,i):
        im,mask=prepare_row(self.ds[i],self.image_size)
        x=np.asarray(im,dtype=np.float32)/255.; y=np.asarray(mask,dtype=np.int64)
        if self.augment:
            if np.random.rand()<.5: x=np.flip(x,1).copy(); y=np.flip(y,1).copy()
            if np.random.rand()<.5: x=np.flip(x,0).copy(); y=np.flip(y,0).copy()
            if np.random.rand()<.5: x=np.clip(x*np.random.uniform(.85,1.15),0,1)
        x=(x-self.mean)/self.std
        return torch.tensor(x.transpose(2,0,1),dtype=torch.float32),torch.tensor(y,dtype=torch.long)
