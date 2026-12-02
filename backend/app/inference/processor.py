import io,base64
import numpy as np, torch
from PIL import Image
from app.constants import CLASSES,PALETTE
from app.models.segmentation import build_model
from app.config import CHECKPOINT_DIR,IMAGE_SIZE
class Registry:
    def __init__(self): self.cache={}
    def get(self,name):
        if name not in self.cache:
            p=CHECKPOINT_DIR/f"{name}_best.pt"
            if not p.exists(): raise FileNotFoundError(f"Missing checkpoint: {p}")
            ck=torch.load(p,map_location="cpu")
            m=build_model(name,pretrained=False); m.load_state_dict(ck["model_state"]); m.eval()
            self.cache[name]=m
        return self.cache[name]
registry=Registry()
def b64(im):
    b=io.BytesIO(); im.save(b,format="PNG"); return base64.b64encode(b.getvalue()).decode()
def fake_mask(image):
    h,w=image.height,image.width; yy,xx=np.mgrid[:h,:w]; lab=np.zeros((h,w),np.uint8)
    lab[(yy>h*.55)&(np.sin(xx/23)+np.cos(yy/18)>.15)]=2
    lab[(yy<h*.35)&(np.sin(xx/16)>.5)]=1
    lab[((xx-w*.72)**2+(yy-h*.72)**2)<(min(h,w)*.12)**2]=3
    return lab
def predict(image,name="deeplabv3",demo=False):
    original=image.convert("RGB")
    if demo: labels=fake_mask(original); simulated=True
    else:
        m=registry.get(name); im=original.resize((IMAGE_SIZE,IMAGE_SIZE),Image.Resampling.BILINEAR)
        x=np.asarray(im,dtype=np.float32)/255
        x=(x-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
        with torch.no_grad(): labels=m(torch.tensor(x.transpose(2,0,1),dtype=torch.float32)[None]).argmax(1)[0].numpy()
        labels=np.asarray(Image.fromarray(labels.astype("uint8")).resize(original.size,Image.Resampling.NEAREST))
        simulated=False
    rgb=np.zeros((*labels.shape,3),dtype=np.uint8); counts={}
    for i,c in enumerate(CLASSES): rgb[labels==i]=PALETTE[i]; counts[c]=int((labels==i).sum())
    mask=Image.fromarray(rgb); overlay=Image.blend(original,mask,0.48)
    return {"model":name,"simulated":simulated,"classes":CLASSES,"pixel_counts":counts,
            "original":"data:image/png;base64,"+b64(original),
            "mask":"data:image/png;base64,"+b64(mask),
            "overlay":"data:image/png;base64,"+b64(overlay)}
