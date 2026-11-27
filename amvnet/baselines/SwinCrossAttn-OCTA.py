"""
Baseline: Dual-Stream Swin-Tiny + Bidirectional Cross-Attention (OCTA-500).
Reference: Liu et al., ICCV 2021 (torchvision.models.swin_t).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from ._common import ImageNetNorm, extract_center3_2d, load_2d_backbone_weights


class SwinCrossAttn_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.norm = ImageNetNorm()
        s1 = load_2d_backbone_weights(tv_models.swin_t(weights=None), "swin_t", pretrained_dir, use_torchvision_pretrained)
        s2 = load_2d_backbone_weights(tv_models.swin_t(weights=None), "swin_t", pretrained_dir, use_torchvision_pretrained)
        self.enc_oct = nn.Sequential(s1.features, s1.norm)
        self.enc_octa = nn.Sequential(s2.features, s2.norm)
        self.proj_oct = nn.Linear(768, embed_dim)
        self.proj_octa = nn.Linear(768, embed_dim)
        self.attn_1to2 = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
        self.attn_2to1 = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim * 2, num_classes))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        x1 = F.interpolate(extract_center3_2d(oct_vol), size=(224, 224), mode="bilinear", align_corners=False)
        x2 = F.interpolate(extract_center3_2d(octa_vol), size=(224, 224), mode="bilinear", align_corners=False)
        t1 = self.proj_oct(self.enc_oct(self.norm(x1)).flatten(1, 2))
        t2 = self.proj_octa(self.enc_octa(self.norm(x2)).flatten(1, 2))
        c1, _ = self.attn_1to2(t1, t2, t2)
        c2, _ = self.attn_2to1(t2, t1, t1)
        f1 = self.ln1(t1 + c1).mean(dim=1)
        f2 = self.ln2(t2 + c2).mean(dim=1)
        return self.classifier(torch.cat([f1, f2], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return SwinCrossAttn_OCTA(num_classes=num_classes, pretrained_dir=pretrained_dir, use_torchvision_pretrained=use_torchvision_pretrained)
