"""
Baseline: Two-Stream CNN with Spatially-Invariant Fusion (GAMMA).
Reference: Wang et al., IEEE JBHI 2022 (https://github.com/li-xirong/mmc-amd).
Input adapter: center-3 OCT B-scans + native RGB CFP -> (B, 3, H, W) each.
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models

from ._common import ImageNetNorm, extract_center3_2d, load_2d_backbone_weights


class TwoStreamCNN_GAMMA(nn.Module):
    def __init__(self, num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        m_oct = load_2d_backbone_weights(tv_models.resnet18(weights=None), "resnet18", pretrained_dir, use_torchvision_pretrained)
        m_cfp = load_2d_backbone_weights(tv_models.resnet18(weights=None), "resnet18", pretrained_dir, use_torchvision_pretrained)
        self.enc_oct = nn.Sequential(*list(m_oct.children())[:-1])
        self.enc_cfp = nn.Sequential(*list(m_cfp.children())[:-1])
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 * 2, num_classes))

    def forward(self, oct_vol: torch.Tensor, cfp_img: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(self.norm(extract_center3_2d(oct_vol))).flatten(1)
        f_cfp = self.enc_cfp(self.norm(cfp_img)).flatten(1)
        return self.classifier(torch.cat([f_oct, f_cfp], dim=1)), None


def build_model(num_classes: int = 3, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return TwoStreamCNN_GAMMA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
