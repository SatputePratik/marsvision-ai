import torch
def run_epoch(model,loader,loss_fn,device,optimizer=None):
    train=optimizer is not None; model.train(train); total=0.; n=0
    with (torch.enable_grad() if train else torch.no_grad()):
        for x,y in loader:
            x=x.to(device); y=y.to(device); logits=model(x); loss=loss_fn(logits,y)
            if train:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            total+=loss.item()*len(x); n+=len(x)
    return total/max(n,1)
