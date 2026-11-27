import torch
import torch.nn as nn
import torch.nn.functional as F


class ZAxisCrossAttention(nn.Module):
    """
    Unidirectional Z-Axis Cross-Attention along each vertical A-scan column.
    Projection Artifacts propagate downward along the depth axis Z. Attending OCTA queries (Q)
    to co-registered OCT keys/values (K, V) column-wise suppresses projection artifacts while
    preserving deep Lesion flow, reducing complexity from O(h^2 w^2 C) to O(w h^2 C).
    """

    def __init__(self, dim: int, num_heads: int = 4, max_z: int = 32, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.z_pos = nn.Parameter(torch.zeros(1, max_z, dim))
        nn.init.trunc_normal_(self.z_pos, std=0.02)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def _get_z_pos(self, h: int) -> torch.Tensor:
        if h == self.z_pos.shape[1]:
            return self.z_pos
        pos = self.z_pos.transpose(1, 2)
        pos = F.interpolate(pos, size=h, mode="linear", align_corners=False)
        return pos.transpose(1, 2)

    def forward(self, f_octa: torch.Tensor, f_oct: torch.Tensor) -> torch.Tensor:
        BN, C, h, w = f_octa.shape
        q_in = f_octa.permute(0, 3, 2, 1).reshape(BN * w, h, C)
        kv_in = f_oct.permute(0, 3, 2, 1).reshape(BN * w, h, C)

        z_pos = self._get_z_pos(h)
        q = self.q_proj(self.norm_q(q_in + z_pos))
        k = self.k_proj(self.norm_kv(kv_in + z_pos))
        v = self.v_proj(self.norm_kv(kv_in))

        q = q.view(BN * w, h, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(BN * w, h, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(BN * w, h, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).reshape(BN * w, h, C)
        out = self.proj_drop(self.out_proj(out))
        out = q_in + out

        return out.reshape(BN, w, h, C).permute(0, 3, 2, 1).contiguous()


class ASFB(nn.Module):
    """
    Asymmetric Spatial Fusion Block (ASFB).
    Addresses Structural-Vascular Asymmetry via two-stage unidirectional fusion:
      - Stage 1 (OCT -> OCTA, Anatomical Rectification):
          1) Structural Prior Mask M_anat modulates sparse OCTA: (0.5 + M_anat) * F_OCTA
          2) Z-Axis Cross-Attention suppresses downward Projection Artifacts along depth axis Z
      - Stage 2 (OCTA -> OCT, Selective Vascular Injection):
          F_fuse = GN(F_OCT + gamma * (S_flow * phi(F_OCTA_rect)))
    """

    def __init__(self, dim: int = 256, num_heads: int = 4, use_axial_attn: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_axial_attn = use_axial_attn

        # Stage 1a: Structural Prior Mask M_anat
        self.structural_prior_mask = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=1, bias=False),
            nn.GroupNorm(8, dim // 4),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        # Stage 1b: Z-Axis Cross-Attention
        if use_axial_attn:
            self.z_axis_attn = ZAxisCrossAttention(dim=dim, num_heads=num_heads, dropout=dropout)

        # Stage 2: Selective Vascular Injection (Selectivity Map S_flow + Flow Projection + Learnable Scale gamma)
        self.selectivity_map = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.flow_projection = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.out_norm = nn.GroupNorm(8, dim)

    def forward(self, f_oct: torch.Tensor, f_octa: torch.Tensor) -> torch.Tensor:
        m_anat = self.structural_prior_mask(f_oct)
        f_octa_rect = f_octa * (0.5 + m_anat)

        if self.use_axial_attn:
            f_octa_rect = self.z_axis_attn(f_octa_rect, f_oct)

        s_flow = self.selectivity_map(f_octa_rect)
        f_fuse = f_oct + self.gamma * (s_flow * self.flow_projection(f_octa_rect))
        return self.out_norm(f_fuse)


class ConcatFusion(nn.Module):
    """Ablation variant: naive channel concatenation + 1x1 projection."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )

    def forward(self, f_oct: torch.Tensor, f_octa: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([f_oct, f_octa], dim=1))


class SymmetricDiffFusion(nn.Module):
    """Ablation variant: symmetric bidirectional difference fusion with SE reweighting."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.se_x = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid(),
        )
        self.se_y = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(dim * 4, dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )

    def forward(self, f_oct: torch.Tensor, f_octa: torch.Tensor) -> torch.Tensor:
        dx = f_oct - f_octa
        dy = f_octa - f_oct
        rx = torch.cat([f_oct, dx * self.se_x(dx)], dim=1)
        ry = torch.cat([f_octa, dy * self.se_y(dy)], dim=1)
        return self.proj(torch.cat([rx, ry], dim=1))
