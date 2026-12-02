import argparse,random,numpy as np,torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from app.data.torch_dataset import AI4MarsDataset
from app.data.ai4mars import class_counts
from app.models.segmentation import build_model
from app.training.engine import run_epoch
from app.config import CHECKPOINT_DIR
def main():
 p=argparse.ArgumentParser(); p.add_argument("--model",choices=["deeplabv3","segformer"],default="deeplabv3"); p.add_argument("--epochs",type=int,default=20); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--image-size",type=int,default=320); p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--limit",type=int,default=0); args=p.parse_args()
 random.seed(42); np.random.seed(42); torch.manual_seed(42)
 ds=load_dataset("hassanjbara/AI4MARS",split="train")
 if args.limit: ds=ds.select(range(min(args.limit,len(ds))))
 split=ds.train_test_split(test_size=.1,seed=42)
 tr=AI4MarsDataset(split["train"],args.image_size,True); va=AI4MarsDataset(split["test"],args.image_size,False)
 tl=DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=2); vl=DataLoader(va,batch_size=args.batch_size,num_workers=2)
 device="cuda" if torch.cuda.is_available() else "cpu"; model=build_model(args.model).to(device)
 counts=class_counts(split["train"],limit=2000); freq=counts/max(counts.sum(),1); weights=torch.tensor(1-np.r_[freq],dtype=torch.float32,device=device)
 weights=weights/weights.mean()
 loss=torch.nn.CrossEntropyLoss(weight=weights,ignore_index=255); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
 sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.5); best=float("inf"); CHECKPOINT_DIR.mkdir(exist_ok=True,parents=True)
 for ep in range(args.epochs):
  t=run_epoch(model,tl,loss,device,opt); v=run_epoch(model,vl,loss,device); sched.step(v)
  print(f"epoch {ep+1}: train_loss={t:.5f} val_loss={v:.5f}")
  if v<best:
   best=v; torch.save({"model_state":model.state_dict(),"model":args.model,"image_size":args.image_size},CHECKPOINT_DIR/f"{args.model}_best.pt")
 print("best validation loss",best)
if __name__=="__main__": main()
