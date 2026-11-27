"""
Baseline: Dual-Stream 3D DenseNet-121 (OCTA-500).
Reference: Standard 3D DenseNet-121 medical volume classification architecture (trained from scratch).
Input adapter: 32 uniform slices resized to (B, 1, 32, 112, 112) per modality.
"""
import torch
import torch.nn as nn

from ._common import DenseNet3D121Encoder, volume_to_3d_tensor


class DenseNet3D121_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.enc_oct = DenseNet3D121Encoder(in_channels=1)
        self.enc_octa = DenseNet3D121Encoder(in_channels=1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.enc_oct.out_dim + self.enc_octa.out_dim, num_classes))

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        f_oct = self.enc_oct(volume_to_3d_tensor(oct_vol, depth=32, size_hw=112, out_ch=1))
        f_octa = self.enc_octa(volume_to_3d_tensor(octa_vol, depth=32, size_hw=112, out_ch=1))
        return self.classifier(torch.cat([f_oct, f_octa], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return DenseNet3D121_OCTA(num_classes=num_classes)
