import os
from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models

from .asab import ASAB, Center3PassThrough, MeanGroupAggregator
from .asfb import ASFB, ConcatFusion, SymmetricDiffFusion


def build_2d_encoder(
    backbone: str, pretrained_path: str = "", use_torchvision_pretrained: bool = False
) -> Tuple[nn.Module, int]:
    """
    Build a 2D spatial encoder supporting both offline weight files and torchvision pretrained weights.
    """
    load_local = bool(pretrained_path and len(pretrained_path.strip()) > 0 and os.path.isfile(pretrained_path))
    use_tv = (not load_local) and use_torchvision_pretrained

    if backbone == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if use_tv else None
        model = tv_models.convnext_tiny(weights=weights)
        out_ch = 768
        encoder = model.features
    elif backbone == "convnext_small":
        weights = tv_models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if use_tv else None
        model = tv_models.convnext_small(weights=weights)
        out_ch = 768
        encoder = model.features
    elif backbone == "resnet34":
        weights = tv_models.ResNet34_Weights.IMAGENET1K_V1 if use_tv else None
        model = tv_models.resnet34(weights=weights)
        out_ch = 512
        encoder = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    if load_local:
        state = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)

    return encoder, out_ch


class GatedMILPooling(nn.Module):
    """Gated Attention Multiple Instance Learning Pooling along Y-axis Slice Groups."""

    def __init__(self, dim: int = 256, max_groups: int = 64, dropout: float = 0.2):
        super().__init__()
        self.y_pos = nn.Parameter(torch.zeros(1, max_groups, dim))
        nn.init.trunc_normal_(self.y_pos, std=0.02)

        self.attn_v = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(dim, dim // 2), nn.Sigmoid())
        self.attn_w = nn.Linear(dim // 2, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = x.shape
        h = x + self.y_pos[:, :N, :] if N > 1 else x
        scores = self.attn_w(self.drop(self.attn_v(h) * self.attn_u(h))).squeeze(-1)
        group_weights = torch.softmax(scores, dim=1)
        z_vol = torch.sum(x * group_weights.unsqueeze(-1), dim=1)
        return z_vol, group_weights


class AMVNet(nn.Module):
    """
    Asymmetric Multi-modal Volumetric Network (AMVNet) for 3D OCT + OCTA B-scan Classification:
      1. Adaptive Slice-Group Aggregation Block (ASAB)
      2. Unshared Dual-Stream 2D Backbone (ConvNeXt-Tiny)
      3. Asymmetric Spatial Fusion Block (ASFB)
      4. Volume-Level Gated MIL Pooling -> Classifier Head
    """

    def __init__(
        self,
        num_classes: int = 4,
        backbone: str = "convnext_tiny",
        pretrained_path: str = "",
        use_torchvision_pretrained: bool = False,
        group_size: int = 16,
        embed_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
        aggregation_mode: str = "asab",
        fusion_mode: str = "asfb",
    ):
        super().__init__()
        self.aggregation_mode = aggregation_mode
        self.fusion_mode = fusion_mode

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if aggregation_mode == "asab":
            self.oct_asab = ASAB(group_size=group_size, modality="oct", use_weighting=True)
            self.octa_asab = ASAB(group_size=group_size, modality="octa", use_weighting=True)
        elif aggregation_mode == "asab_no_weighting":
            self.oct_asab = ASAB(group_size=group_size, modality="oct", use_weighting=False)
            self.octa_asab = ASAB(group_size=group_size, modality="octa", use_weighting=False)
        elif aggregation_mode == "mean":
            self.oct_asab = MeanGroupAggregator(group_size=group_size)
            self.octa_asab = MeanGroupAggregator(group_size=group_size)
        elif aggregation_mode == "center3":
            self.oct_asab = Center3PassThrough()
            self.octa_asab = Center3PassThrough()
        else:
            raise ValueError(f"Unknown aggregation_mode: {aggregation_mode}")

        self.use_oct = fusion_mode != "octa_only"
        self.use_octa = fusion_mode != "oct_only"

        if self.use_oct:
            self.enc_oct, feat_ch = build_2d_encoder(backbone, pretrained_path, use_torchvision_pretrained)
            self.proj_oct = nn.Sequential(
                nn.Conv2d(feat_ch, embed_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dim),
                nn.GELU(),
            )
        if self.use_octa:
            self.enc_octa, feat_ch = build_2d_encoder(backbone, pretrained_path, use_torchvision_pretrained)
            self.proj_octa = nn.Sequential(
                nn.Conv2d(feat_ch, embed_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dim),
                nn.GELU(),
            )

        if fusion_mode == "asfb":
            self.fusion = ASFB(dim=embed_dim, num_heads=num_heads, use_axial_attn=True)
        elif fusion_mode == "asfb_no_axial":
            self.fusion = ASFB(dim=embed_dim, num_heads=num_heads, use_axial_attn=False)
        elif fusion_mode == "concat":
            self.fusion = ConcatFusion(dim=embed_dim)
        elif fusion_mode == "sym_diff":
            self.fusion = SymmetricDiffFusion(dim=embed_dim)
        elif fusion_mode in ("oct_only", "octa_only"):
            self.fusion = None
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.spatial_gap = nn.AdaptiveAvgPool2d(1)
        self.mil_pool = GatedMILPooling(dim=embed_dim, dropout=0.2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def _norm_img(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.im_mean) / self.im_std

    def get_param_groups(self, lr_backbone: float, lr_head: float):
        backbone_params, head_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("enc_oct.") or name.startswith("enc_octa."):
                backbone_params.append(param)
            else:
                head_params.append(param)
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = oct_vol.shape[0]
        N = None

        if self.use_oct:
            oct_groups, N = self.oct_asab(oct_vol)
            f_oct = self.proj_oct(self.enc_oct(self._norm_img(oct_groups)))

        if self.use_octa:
            octa_groups, N = self.octa_asab(octa_vol)
            f_octa = self.proj_octa(self.enc_octa(self._norm_img(octa_groups)))

        if self.fusion_mode == "oct_only":
            f_fuse = f_oct
        elif self.fusion_mode == "octa_only":
            f_fuse = f_octa
        else:
            f_fuse = self.fusion(f_oct, f_octa)

        group_vecs = self.spatial_gap(f_fuse).flatten(1).view(B, N, -1)
        z_vol, group_weights = self.mil_pool(group_vecs)
        logits = self.classifier(z_vol)
        return logits, group_weights
