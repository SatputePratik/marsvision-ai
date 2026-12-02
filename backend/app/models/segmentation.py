import torch
from torch import nn
class DeepLabV3Plus(nn.Module):
    def __init__(self,classes=4,pretrained=True):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net=smp.DeepLabV3Plus(encoder_name="resnet50",encoder_weights="imagenet" if pretrained else None,in_channels=3,classes=classes)
    def forward(self,x): return self.net(x)
class SegFormer(nn.Module):
    def __init__(self,classes=4,checkpoint="nvidia/mit-b0"):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        self.net=SegformerForSemanticSegmentation.from_pretrained(checkpoint,num_labels=classes,ignore_mismatched_sizes=True)
    def forward(self,x):
        y=self.net(pixel_values=x).logits
        return torch.nn.functional.interpolate(y,size=x.shape[-2:],mode="bilinear",align_corners=False)
def build_model(name,pretrained=True):
    if name=="deeplabv3": return DeepLabV3Plus(pretrained=pretrained)
    if name=="segformer": return SegFormer()
    raise ValueError("model must be deeplabv3 or segformer")
