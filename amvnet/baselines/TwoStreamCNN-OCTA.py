"""
Baseline: Two-Stream CNN with Spatially-Invariant Fusion (OCTA-500).
Reference: Wang et al., IEEE JBHI 2022 (https://github.com/li-xirong/mmc-amd).
Input adapter: center-3 B-scans (c-15, c, c+15) -> (B, 3, H, W) for both OCT and OCTA.
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models

from ._common import ImageNetNorm, extract_center3_2d, load_2d_backbone_weights


class TwoStreamCNN_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        m_oct = load_2d_backbone_weights(tv_models.resnet18(weights=None), "resnet18", pretrained_dir, use_torchvision_pretrained)
        m_octa = load_2d_backbone_weights(tv_models.resnet18(weights=None), "resnet18", pretrained_dir, use_torchvision_pretrained)
        self.enc_oct = nn.Sequential(*list(m_oct.children())[:-1])
        self.enc_octa = nn.Sequential(*list(m_octa.children())[:-1])
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 * 2, num_classes))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(self.norm(extract_center3_2d(oct_vol))).flatten(1)
        f_octa = self.enc_octa(self.norm(extract_center3_2d(octa_vol))).flatten(1)
        return self.classifier(torch.cat([f_oct, f_octa], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return TwoStreamCNN_OCTA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
