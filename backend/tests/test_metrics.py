import numpy as np
from app.evaluation.metrics import confusion_matrix,summarize
def test_perfect(): 
 y=np.array([[0,1],[2,3]]); m=summarize(confusion_matrix(y,y)); assert m["mean_iou"]==1 and m["pixel_accuracy"]==1
def test_ignore():
 cm=confusion_matrix(np.array([[0,1,1]]),np.array([[0,255,1]])); assert cm.sum()==2
