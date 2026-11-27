"""
Baseline: MultiModalNet CNN-ViT Hybrid (OCTA-500).
Reference: Aydin et al., IEEE UBMK 2025.
Input adapter: OCT center-3 B-scans -> ViT-B/16; OCTA [mean, max, center] 3-channel map -> ResNet-101.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from ._common import ImageNetNorm, extract_center3_2d, load_2d_backbone_weights


class MultiModalNet_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        r101 = load_2d_backbone_weights(tv_models.resnet101(weights=None), "resnet101", pretrained_dir, use_torchvision_pretrained)
        self.octa_cnn = nn.Sequential(*list(r101.children())[:-1])
        self.oct_vit = load_2d_backbone_weights(tv_models.vit_b_16(weights=None), "vit_b_16", pretrained_dir, use_torchvision_pretrained)
        self.oct_vit.heads = nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2048 + 768, num_classes))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        x_oct = F.interpolate(extract_center3_2d(oct_vol), size=(224, 224), mode="bilinear", align_corners=False)
        x_octa = torch.stack([octa_vol.mean(dim=1), octa_vol.max(dim=1).values, octa_vol[:, octa_vol.shape[1] // 2]], dim=1)
        x_octa = F.interpolate(x_octa, size=(224, 224), mode="bilinear", align_corners=False)
        f_oct = self.oct_vit(self.norm(x_oct))
        f_octa = self.octa_cnn(self.norm(x_octa)).flatten(1)
        return self.classifier(torch.cat([f_oct, f_octa], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return MultiModalNet_OCTA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
