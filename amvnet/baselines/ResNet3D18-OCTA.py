"""
Baseline: Dual-Stream 3D ResNet-18 (OCTA-500).
Reference: Tran et al., CVPR 2018 (torchvision.models.video.r3d_18, trained from scratch).
Input adapter: 32 uniform slices resized to (B, 3, 32, 112, 112) per modality.
"""
import torch
import torch.nn as nn
import torchvision.models.video as tv_video

from ._common import volume_to_3d_tensor


class ResNet3D18_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.enc_oct = tv_video.r3d_18(weights=None)
        self.enc_octa = tv_video.r3d_18(weights=None)
        self.enc_oct.fc = nn.Identity()
        self.enc_octa.fc = nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 * 2, num_classes))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(volume_to_3d_tensor(oct_vol, depth=32, size_hw=112, out_ch=3))
        f_octa = self.enc_octa(volume_to_3d_tensor(octa_vol, depth=32, size_hw=112, out_ch=3))
        return self.classifier(torch.cat([f_oct, f_octa], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return ResNet3D18_OCTA(num_classes=num_classes)
