import argparse,json,torch,numpy as np
from datasets import load_dataset
from torch.utils.data import DataLoader
from app.data.torch_dataset import AI4MarsDataset
from app.models.segmentation import build_model
from app.evaluation.metrics import confusion_matrix,summarize
def main():
 p=argparse.ArgumentParser(); p.add_argument("--model",choices=["deeplabv3","segformer"],required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--split",choices=["test_min1","test_min2","test_min3"],default="test_min3"); p.add_argument("--batch-size",type=int,default=4); p.add_argument("--image-size",type=int,default=320); a=p.parse_args()
 ds=load_dataset("hassanjbara/AI4MARS",split=a.split); dl=DataLoader(AI4MarsDataset(ds,a.image_size),batch_size=a.batch_size)
 ck=torch.load(a.checkpoint,map_location="cpu"); m=build_model(a.model,pretrained=False); m.load_state_dict(ck["model_state"]); dev="cuda" if torch.cuda.is_available() else "cpu"; m.to(dev).eval(); cm=np.zeros((4,4),dtype=np.int64)
 with torch.no_grad():
  for x,y in dl:
   pred=m(x.to(dev)).argmax(1).cpu().numpy(); cm+=confusion_matrix(pred,y.numpy())
 out=summarize(cm); out.update({"model":a.model,"split":a.split}); print(json.dumps(out,indent=2))
if __name__=="__main__": main()
