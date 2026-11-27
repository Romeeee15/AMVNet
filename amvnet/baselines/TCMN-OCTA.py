"""
Baseline: TCMN (Transformer-based Cross-Modal Multi-Contrast Network, OCTA-500).
Reference: Yu & Zhu, Biocybernetics and Biomedical Engineering 2023.
Input adapter: uniformly samples M=16 real B-scans per modality -> 2D InAtt-Trans -> 3D SlAtt-Trans.
"""
import torch
import torch.nn as nn

from ._common import extract_uniform_slices


class InAttSliceEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, num_heads: int = 4, depth: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=4, padding=3, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(embed_dim), nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.in_att = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x).flatten(2).transpose(1, 2)
        return self.norm(self.in_att(tokens + self.pos_embed).mean(dim=1))


class SlAttVolumeTransformer(nn.Module):
    def __init__(self, embed_dim: int = 256, num_slices: int = 16, num_heads: int = 4, depth: int = 2):
        super().__init__()
        self.slice_pos = nn.Parameter(torch.zeros(1, num_slices, embed_dim))
        nn.init.trunc_normal_(self.slice_pos, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.sl_att = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, slice_tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.sl_att(slice_tokens + self.slice_pos[:, : slice_tokens.shape[1], :]).mean(dim=1))


class TCMN_OCTA(nn.Module):
    def __init__(self, num_classes: int = 4, num_slices: int = 16, embed_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.num_slices = num_slices
        self.oct_in_att = InAttSliceEncoder(embed_dim=embed_dim)
        self.oct_sl_att = SlAttVolumeTransformer(embed_dim=embed_dim, num_slices=num_slices)
        self.octa_in_att = InAttSliceEncoder(embed_dim=embed_dim)
        self.octa_sl_att = SlAttVolumeTransformer(embed_dim=embed_dim, num_slices=num_slices)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(embed_dim, num_classes),
        )

    def forward(self, oct_vol: torch.Tensor, octa_vol: torch.Tensor) -> tuple[torch.Tensor, None]:
        B = oct_vol.shape[0]
        s_oct = extract_uniform_slices(oct_vol, self.num_slices)
        s_octa = extract_uniform_slices(octa_vol, self.num_slices)
        M, H, W = s_oct.shape[1], s_oct.shape[2], s_oct.shape[3]
        t_oct = self.oct_in_att(s_oct.reshape(B * M, 1, H, W)).view(B, M, -1)
        t_octa = self.octa_in_att(s_octa.reshape(B * M, 1, H, W)).view(B, M, -1)
        return self.classifier(torch.cat([self.oct_sl_att(t_oct), self.octa_sl_att(t_octa)], dim=1)), None


def build_model(num_classes: int = 4, pretrained_dir: str = "", use_torchvision_pretrained: bool = False) -> nn.Module:
    return TCMN_OCTA(num_classes=num_classes)
