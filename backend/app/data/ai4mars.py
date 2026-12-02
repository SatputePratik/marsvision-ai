import numpy as np
from PIL import Image
from datasets import load_dataset
from app.constants import IGNORE_INDEX

def load_ai4mars():
    return load_dataset("hassanjbara/AI4MARS")

def _mask_array(value):
    a=np.asarray(value)
    if a.ndim==3: a=a[...,0]
    return a.astype(np.uint8)

def prepare_row(row,image_size=320):
    image=row["image"].convert("RGB")
    label=_mask_array(row["label_mask"])
    for key in ("rover_mask","range_mask"):
        if row.get(key) is not None:
            label[_mask_array(row[key])>0]=IGNORE_INDEX
    image=image.resize((image_size,image_size),Image.Resampling.BILINEAR)
    mask=Image.fromarray(label,mode="L").resize((image_size,image_size),Image.Resampling.NEAREST)
    return image,mask

def class_counts(ds,limit=2000):
    counts=np.zeros(4,dtype=np.int64)
    for row in ds.select(range(min(limit,len(ds)))):
        if not row.get("has_labels",True): continue
        _,m=prepare_row(row)
        a=np.asarray(m); a=a[a!=IGNORE_INDEX]
        counts+=np.bincount(a,minlength=4)[:4]
    return counts
