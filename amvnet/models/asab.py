import torch
import torch.nn as nn
import torch.nn.functional as F


class ASAB(nn.Module):
    """
    Adaptive Slice-Group Aggregation Block (ASAB).
    Resolves the Volume Representation Trade-off (Inter-Slice Redundancy vs. Lesion Coverage):
      1. Context-aware voxel-wise weighting: lightweight 3D conv branch predicting voxel-wise
         weights W_g in (0, 1) to suppress isolated speckle noise across k adjacent B-scans.
      2. Modality-specific projection:
           - OCT Branch  (dense structure): [weighted AvgPool, AvgPool, Std Pool] across k slices
           - OCTA Branch (sparse flow):     [MaxPool, weighted AvgPool, Softmax Pool] on gated flow
      3. Residual Refinement: 3x3 Conv2D -> GroupNorm -> GELU -> 1x1 Conv2D (Zero-Init) with identity skip.
    """

    def __init__(self, group_size: int = 16, modality: str = "oct", mid_ch: int = 4, use_weighting: bool = True):
        super().__init__()
        assert modality in ("oct", "octa")
        self.group_size = group_size
        self.modality = modality
        self.use_weighting = use_weighting

        # Context-aware voxel-wise weighting -> W_g
        if use_weighting:
            self.voxel_weighting = nn.Sequential(
                nn.Conv3d(1, mid_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(2, mid_ch),
                nn.GELU(),
                nn.Conv3d(mid_ch, 1, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.voxel_weighting = None

        # Zero-initialized Residual Refinement
        self.residual_refine = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(3, 12),
            nn.GELU(),
            nn.Conv2d(12, 3, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.residual_refine[-1].weight)
        nn.init.zeros_(self.residual_refine[-1].bias)

        if modality == "octa":
            self.soft_temp = nn.Parameter(torch.tensor(5.0))

    def forward(self, vol: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Args:
            vol: (B, L, H, W) float tensor in [0, 1]
        Returns:
            aggregated: (B * N, 3, H, W)
            num_groups: N = L // k
        """
        B, L, H, W = vol.shape
        k = self.group_size
        assert L % k == 0, f"Slice count {L} not divisible by group_size {k}"
        N = L // k

        x = vol.view(B * N, 1, k, H, W)
        w_map = self.voxel_weighting(x) if self.use_weighting else torch.ones_like(x)

        x_sq = x.squeeze(1)
        w_sq = w_map.squeeze(1)
        eps = 1e-6

        if self.modality == "oct":
            w_mean = (x_sq * w_sq).sum(dim=1) / (w_sq.sum(dim=1) + eps)
            u_mean = x_sq.mean(dim=1)
            local_std = torch.sqrt(x_sq.var(dim=1, unbiased=False) + eps)
            proj = torch.stack([w_mean, u_mean, local_std], dim=1)
        else:
            gated_flow = x_sq * w_sq
            g_mip = gated_flow.max(dim=1).values
            g_mean = gated_flow.sum(dim=1) / (w_sq.sum(dim=1) + eps)
            temp = F.softplus(self.soft_temp)
            soft_w = torch.softmax(temp * gated_flow, dim=1)
            g_soft = (soft_w * gated_flow).sum(dim=1)
            proj = torch.stack([g_mip, g_mean, g_soft], dim=1)

        out = proj + self.residual_refine(proj)
        return out, N


class MeanGroupAggregator(nn.Module):
    """Ablation variant: unweighted mean pooling across each k-slice Slice Group."""

    def __init__(self, group_size: int = 16):
        super().__init__()
        self.group_size = group_size

    def forward(self, vol: torch.Tensor) -> tuple[torch.Tensor, int]:
        B, L, H, W = vol.shape
        N = L // self.group_size
        x = vol.view(B * N, self.group_size, H, W).mean(dim=1, keepdim=True)
        return x.repeat(1, 3, 1, 1), N


class Center3PassThrough(nn.Module):
    """Ablation variant: sparse slicing using three fixed central B-scans (c-15, c, c+15)."""

    def forward(self, vol: torch.Tensor) -> tuple[torch.Tensor, int]:
        assert vol.shape[1] == 3, f"Expected 3 slices for center3 mode, got {vol.shape[1]}"
        return vol, 1
