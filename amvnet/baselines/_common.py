import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def load_2d_backbone_weights(
    model: nn.Module,
    arch_name: str,
    pretrained_dir: str = "",
    use_torchvision_pretrained: bool = False,
) -> nn.Module:
    """
    Load pretrained weights for 2D backbones either from a local offline directory
    or from torchvision official weights when internet access is enabled.
    """
    candidates = {
        "resnet18": (["resnet18.pth", "resnet18-f37072fd.pth"], tv_models.ResNet18_Weights.IMAGENET1K_V1),
        "resnet34": (["resnet34.pth", "resnet34-b627a593.pth"], tv_models.ResNet34_Weights.IMAGENET1K_V1),
        "resnet101": (["resnet101.pth", "resnet101-cd907fc2.pth", "resnet101-63fe2227.pth"], tv_models.ResNet101_Weights.IMAGENET1K_V2),
        "vit_b_16": (["vit_b_16.pth", "vit_b_16-c867db91.pth"], tv_models.ViT_B_16_Weights.IMAGENET1K_V1),
        "swin_t": (["swin_t.pth", "swin_t-704ceda3.pth"], tv_models.Swin_T_Weights.IMAGENET1K_V1),
        "densenet121": (["densenet121.pth", "densenet121-a639ec97.pth"], tv_models.DenseNet121_Weights.IMAGENET1K_V1),
    }
    fnames, tv_weight_enum = candidates[arch_name]
    if pretrained_dir and os.path.isdir(pretrained_dir):
        for fname in fnames:
            fpath = os.path.join(pretrained_dir, fname)
            if os.path.isfile(fpath):
                state = torch.load(fpath, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                elif isinstance(state, dict) and "model" in state:
                    state = state["model"]
                model.load_state_dict(state, strict=False)
                return model

    if use_torchvision_pretrained:
        state = tv_weight_enum.get_state_dict(progress=True)
        model.load_state_dict(state, strict=False)
    return model


def extract_center3_2d(vol: torch.Tensor) -> torch.Tensor:
    """
    Input adapter for 2D baselines on 3D B-scan volumes: (B, L, H, W) -> (B, 3, H, W).
    Selects three fixed central B-scans [c-15, c, c+15] (or returns directly if L==3).
    """
    _, L, _, _ = vol.shape
    if L == 3:
        return vol
    c = L // 2
    idx = [max(0, c - 15), c, min(L - 1, c + 15)]
    return vol[:, idx, :, :].contiguous()


def extract_uniform_slices(vol: torch.Tensor, num_slices: int = 16) -> torch.Tensor:
    """Uniformly sample `num_slices` real B-scans along Y: (B, L, H, W) -> (B, num_slices, H, W)."""
    _, L, _, _ = vol.shape
    idx = torch.linspace(0, L - 1, steps=num_slices, device=vol.device).long()
    return vol[:, idx, :, :].contiguous()


def volume_to_3d_tensor(vol: torch.Tensor, depth: int = 32, size_hw: int = 112, out_ch: int = 3) -> torch.Tensor:
    """
    Input adapter for 3D CNN baselines:
      (B, L, H, W) -> uniform `depth` slices -> trilinear resize to (depth, size_hw, size_hw) -> (B, out_ch, D, H, W).
    """
    x = extract_uniform_slices(vol, num_slices=depth).unsqueeze(1)
    if x.shape[-2] != size_hw or x.shape[-1] != size_hw:
        x = F.interpolate(x, size=(depth, size_hw, size_hw), mode="trilinear", align_corners=False)
    if out_ch > 1:
        x = x.repeat(1, out_ch, 1, 1, 1)
    return x


class ImageNetNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class DenseLayer3D(nn.Module):
    def __init__(self, in_ch: int, growth_rate: int = 32, bn_size: int = 4, drop_rate: float = 0.0):
        super().__init__()
        inter_ch = bn_size * growth_rate
        self.norm1 = nn.BatchNorm3d(in_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(in_ch, inter_ch, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm3d(inter_ch)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(inter_ch, growth_rate, kernel_size=3, padding=1, bias=False)
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.conv2(self.relu2(self.norm2(out)))
        if self.drop_rate > 0:
            out = F.dropout3d(out, p=self.drop_rate, training=self.training)
        return torch.cat([x, out], dim=1)


class DenseBlock3D(nn.Module):
    def __init__(self, num_layers: int, in_ch: int, growth_rate: int = 32, bn_size: int = 4, drop_rate: float = 0.0):
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(num_layers):
            layers.append(DenseLayer3D(ch, growth_rate, bn_size, drop_rate))
            ch += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Transition3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm3d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.AvgPool3d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseNet3D121Encoder(nn.Module):
    """Standard 3D DenseNet-121 encoder for volumetric medical imaging."""

    def __init__(self, in_channels: int = 1, growth_rate: int = 32, block_config=(6, 12, 24, 16), init_features: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, init_features, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        ch = init_features
        blocks = []
        for i, num_layers in enumerate(block_config):
            blk = DenseBlock3D(num_layers, ch, growth_rate=growth_rate)
            blocks.append(blk)
            ch = blk.out_ch
            if i != len(block_config) - 1:
                out_ch = ch // 2
                blocks.append(Transition3D(ch, out_ch))
                ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.norm_final = nn.BatchNorm3d(ch)
        self.out_dim = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = F.relu(self.norm_final(x), inplace=True)
        return F.adaptive_avg_pool3d(x, 1).flatten(1)


class MMTMBlock(nn.Module):
    """Multimodal Transfer Module (Joze et al., CVPR 2020) for cross-modal squeeze-and-excitation."""

    def __init__(self, dim_a: int, dim_b: int, ratio: int = 4):
        super().__init__()
        dim_z = max(16, int((dim_a + dim_b) / ratio))
        self.fc_squeeze = nn.Linear(dim_a + dim_b, dim_z)
        self.fc_excite_a = nn.Linear(dim_z, dim_a)
        self.fc_excite_b = nn.Linear(dim_z, dim_b)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sq_a = feat_a.mean(dim=tuple(range(2, feat_a.ndim)))
        sq_b = feat_b.mean(dim=tuple(range(2, feat_b.ndim)))
        z = self.relu(self.fc_squeeze(torch.cat([sq_a, sq_b], dim=1)))
        ex_a = torch.sigmoid(self.fc_excite_a(z))
        ex_b = torch.sigmoid(self.fc_excite_b(z))
        while ex_a.ndim < feat_a.ndim:
            ex_a = ex_a.unsqueeze(-1)
        while ex_b.ndim < feat_b.ndim:
            ex_b = ex_b.unsqueeze(-1)
        return feat_a * ex_a, feat_b * ex_b
