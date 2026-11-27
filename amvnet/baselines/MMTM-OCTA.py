"""
Baseline: MMTM (Multimodal Transfer Module for CNN Fusion, OCTA-500).
Reference: Joze et al., CVPR 2020 (https://github.com/haamoon/mmtm).
Input adapter: center-3 B-scans -> Dual ResNet-34 with MMTM inserted after stages 2, 3, and 4.
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models

from ._common import ImageNetNorm, MMTMBlock, extract_center3_2d, load_2d_backbone_weights


class MMTM_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        self.r_oct = load_2d_backbone_weights(tv_models.resnet34(weights=None), "resnet34", pretrained_dir, use_torchvision_pretrained)
        self.r_octa = load_2d_backbone_weights(tv_models.resnet34(weights=None), "resnet34", pretrained_dir, use_torchvision_pretrained)
        self.mmtm2 = MMTMBlock(128, 128, ratio=4)
        self.mmtm3 = MMTMBlock(256, 256, ratio=4)
        self.mmtm4 = MMTMBlock(512, 512, ratio=4)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 * 2, num_classes))

    def _stem_l1(self, r: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return r.layer1(r.maxpool(r.relu(r.bn1(r.conv1(x)))))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        f1 = self._stem_l1(self.r_oct, self.norm(extract_center3_2d(oct_vol)))
        f2 = self._stem_l1(self.r_octa, self.norm(extract_center3_2d(octa_vol)))
        f1, f2 = self.mmtm2(self.r_oct.layer2(f1), self.r_octa.layer2(f2))
        f1, f2 = self.mmtm3(self.r_oct.layer3(f1), self.r_octa.layer3(f2))
        f1, f2 = self.mmtm4(self.r_oct.layer4(f1), self.r_octa.layer4(f2))
        return self.classifier(torch.cat([self.r_oct.avgpool(f1).flatten(1), self.r_octa.avgpool(f2).flatten(1)], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return MMTM_OCTA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
