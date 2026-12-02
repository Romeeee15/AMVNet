from typing import Tuple

import torch
import torch.nn as nn

from .amvnet import GatedMILPooling, build_2d_encoder
from .asab import ASAB, Center3PassThrough, MeanGroupAggregator


class CrossViewASFB(nn.Module):
    """
    Cross-View generalization of ASFB for unregistered 3D OCT B-scan + 2D CFP views (GAMMA):
      1. Structural-Guided Cross-View Attention (OCT Slice Group queries -> CFP spatial tokens)
      2. Selective Residual Injection (CFP context -> OCT representation with learnable scale gamma)
    """

    def __init__(self, dim: int = 256, num_heads: int = 4, max_groups: int = 64, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.group_pos = nn.Parameter(torch.zeros(1, max_groups, dim))
        nn.init.trunc_normal_(self.group_pos, std=0.02)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.selectivity_map = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
        self.ctx_projection = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, oct_groups: torch.Tensor, cfp_tokens: torch.Tensor) -> torch.Tensor:
        B, N, D = oct_groups.shape
        L = cfp_tokens.shape[1]

        q_in = oct_groups + self.group_pos[:, :N, :] if N > 1 else oct_groups
        q = self.q_proj(self.norm_q(q_in))
        k = self.k_proj(self.norm_kv(cfp_tokens))
        v = self.v_proj(self.norm_kv(cfp_tokens))

        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        ctx = self.proj_drop(self.out_proj(ctx))

        s = self.selectivity_map(ctx)
        fused = oct_groups + self.gamma * (s * self.ctx_projection(ctx))
        return self.out_norm(fused)


class AMVNetGamma(nn.Module):
    """AMVNet adaptation for GAMMA (3D OCT B-scan Volume + 2D RGB CFP -> 3-Class Glaucoma Grading)."""

    def __init__(
        self,
        num_classes: int = 3,
        backbone: str = "convnext_tiny",
        pretrained_path: str = "",
        use_torchvision_pretrained: bool = False,
        group_size: int = 16,
        embed_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
        aggregation_mode: str = "asab",
        fusion_mode: str = "cv_asfb",
    ):
        super().__init__()
        self.aggregation_mode = aggregation_mode
        self.fusion_mode = fusion_mode
        self.use_oct = fusion_mode != "cfp_only"
        self.use_cfp = fusion_mode != "oct_only"

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if self.use_oct:
            if aggregation_mode == "asab":
                self.oct_asab = ASAB(group_size=group_size, modality="oct", use_weighting=True)
            elif aggregation_mode == "asab_no_weighting":
                self.oct_asab = ASAB(group_size=group_size, modality="oct", use_weighting=False)
            elif aggregation_mode == "mean":
                self.oct_asab = MeanGroupAggregator(group_size=group_size)
            elif aggregation_mode == "center3":
                self.oct_asab = Center3PassThrough()
            else:
                raise ValueError(f"Unknown aggregation_mode: {aggregation_mode}")

            self.enc_oct, feat_ch = build_2d_encoder(backbone, pretrained_path, use_torchvision_pretrained)
            self.proj_oct = nn.Sequential(
                nn.Conv2d(feat_ch, embed_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dim),
                nn.GELU(),
            )
            self.mil_pool = GatedMILPooling(dim=embed_dim, dropout=0.2)

        if self.use_cfp:
            self.enc_cfp, feat_ch = build_2d_encoder(backbone, pretrained_path, use_torchvision_pretrained)
            self.proj_cfp = nn.Sequential(
                nn.Conv2d(feat_ch, embed_dim, kernel_size=1, bias=False),
                nn.GroupNorm(8, embed_dim),
                nn.GELU(),
            )

        self.spatial_gap = nn.AdaptiveAvgPool2d(1)

        if fusion_mode == "cv_asfb":
            self.cv_coupling = CrossViewASFB(dim=embed_dim, num_heads=num_heads, dropout=0.1)
            self.final_fuse = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        elif fusion_mode == "concat":
            self.final_fuse = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        elif fusion_mode in ("oct_only", "cfp_only"):
            self.final_fuse = None
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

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
            if name.startswith("enc_oct.") or name.startswith("enc_cfp."):
                backbone_params.append(param)
            else:
                head_params.append(param)
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]

    def forward(self, oct_vol: torch.Tensor, cfp_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = oct_vol.shape[0]
        group_weights = None

        if self.use_cfp:
            f_cfp_map = self.proj_cfp(self.enc_cfp(self._norm_img(cfp_img)))
            cfp_vec = self.spatial_gap(f_cfp_map).flatten(1)
            cfp_tokens = f_cfp_map.flatten(2).transpose(1, 2)

        if self.use_oct:
            oct_groups, N = self.oct_asab(oct_vol)
            f_oct_map = self.proj_oct(self.enc_oct(self._norm_img(oct_groups)))
            oct_group_vecs = self.spatial_gap(f_oct_map).flatten(1).view(B, N, -1)

            if self.fusion_mode == "cv_asfb":
                oct_group_vecs = self.cv_coupling(oct_group_vecs, cfp_tokens)

            oct_vec, group_weights = self.mil_pool(oct_group_vecs)

        if self.fusion_mode == "oct_only":
            feat = oct_vec
        elif self.fusion_mode == "cfp_only":
            feat = cfp_vec
        else:
            feat = self.final_fuse(torch.cat([oct_vec, cfp_vec], dim=1))

        logits = self.classifier(feat)
        return logits, group_weights
