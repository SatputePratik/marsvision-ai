import numpy as np
def confusion_matrix(pred,target,k=4,ignore=255):
    p=np.asarray(pred).reshape(-1); t=np.asarray(target).reshape(-1)
    ok=(t!=ignore)&(t>=0)&(t<k)&(p>=0)&(p<k)
    return np.bincount(k*t[ok]+p[ok],minlength=k*k).reshape(k,k)
def summarize(cm):
    cm=np.asarray(cm,dtype=np.float64); tp=np.diag(cm); denom=cm.sum(0)+cm.sum(1)-tp
    iou=np.divide(tp,denom,out=np.zeros_like(tp),where=denom>0)
    return {"iou_per_class":iou.tolist(),"mean_iou":float(iou.mean()),
            "pixel_accuracy":float(tp.sum()/cm.sum()) if cm.sum() else 0.,
            "class_support":cm.sum(1).astype(int).tolist(),"confusion_matrix":cm.astype(int).tolist()}
