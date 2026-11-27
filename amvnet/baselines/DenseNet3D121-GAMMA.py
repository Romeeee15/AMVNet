"""
Baseline: 3D DenseNet-121 (OCT) + 2D DenseNet-121 (CFP) on GAMMA.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from ._common import DenseNet3D121Encoder, ImageNetNorm, load_2d_backbone_weights, volume_to_3d_tensor


class DenseNet3D121_GAMMA(nn.Module):
    def __init__(self, num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        self.enc_oct = DenseNet3D121Encoder(in_channels=1)
        d2d = load_2d_backbone_weights(tv_models.densenet121(weights=None), "densenet121", pretrained_dir, use_torchvision_pretrained)
        self.enc_cfp = d2d.features
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.enc_oct.out_dim + 1024, num_classes))

    def forward(self, oct_vol: torch.Tensor, cfp_img: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(volume_to_3d_tensor(oct_vol, depth=32, size_hw=112, out_ch=1))
        f_cfp = F.adaptive_avg_pool2d(F.relu(self.enc_cfp(self.norm(cfp_img)), inplace=True), 1).flatten(1)
        return self.classifier(torch.cat([f_oct, f_cfp], dim=1)), None


def build_model(num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return DenseNet3D121_GAMMA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
