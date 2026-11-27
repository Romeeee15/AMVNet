"""
Baseline: R(2+1)D-18 (OCT) + 2D ResNet-18 (CFP) on GAMMA.
Reference: Tran et al., CVPR 2018 (3D branch trained from scratch; 2D CFP branch ImageNet pretrained).
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.models.video as tv_video

from ._common import ImageNetNorm, load_2d_backbone_weights, volume_to_3d_tensor


class R2Plus1D18_GAMMA(nn.Module):
    def __init__(self, num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        self.enc_oct = tv_video.r2plus1d_18(weights=None)
        self.enc_oct.fc = nn.Identity()
        m_cfp = load_2d_backbone_weights(tv_models.resnet18(weights=None), "resnet18", pretrained_dir, use_torchvision_pretrained)
        self.enc_cfp = nn.Sequential(*list(m_cfp.children())[:-1])
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 * 2, num_classes))

    def forward(self, oct_vol: torch.Tensor, cfp_img: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(volume_to_3d_tensor(oct_vol, depth=32, size_hw=112, out_ch=3))
        f_cfp = self.enc_cfp(self.norm(cfp_img)).flatten(1)
        return self.classifier(torch.cat([f_oct, f_cfp], dim=1)), None


def build_model(num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return R2Plus1D18_GAMMA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
