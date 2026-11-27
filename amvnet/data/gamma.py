import os
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

GAMMA_CLASS_NAMES = ["non", "early", "mid_advanced"]


def _extract_slice_index(filename: str) -> int:
    m = re.match(r"^(\d+)", filename)
    return int(m.group(1)) if m else -1


def load_gamma_metadata(data_root: str) -> pd.DataFrame:
    """
    Load GAMMA Task 1 (3-class glaucoma grading) 100-subject metadata.
    Automatically detects standard GAMMA folder layouts.
    """
    candidates = [
        data_root,
        os.path.join(data_root, "training"),
        os.path.join(data_root, "Glaucoma_grading", "training"),
        os.path.join(data_root, "grading", "Glaucoma_grading", "training"),
    ]
    base_dir = None
    for cand in candidates:
        if os.path.exists(os.path.join(cand, "glaucoma_grading_training_GT.xlsx")):
            base_dir = cand
            break
    if base_dir is None:
        raise FileNotFoundError(f"glaucoma_grading_training_GT.xlsx not found under {data_root}")

    gt_path = os.path.join(base_dir, "glaucoma_grading_training_GT.xlsx")
    mm_dir = os.path.join(base_dir, "multi-modality_images")
    df = pd.read_excel(gt_path)
    df.columns = [str(c).strip() for c in df.columns]

    records = []
    for _, row in df.iterrows():
        sid = f"{int(row['data']):04d}"
        one_hot = [int(row["non"]), int(row["early"]), int(row["mid_advanced"])]
        label = int(np.argmax(one_hot))

        case_dir = os.path.join(mm_dir, sid)
        cfp_path = os.path.join(case_dir, f"{sid}.jpg")
        if not os.path.exists(cfp_path):
            alt = os.path.join(case_dir, f"{sid}.png")
            if os.path.exists(alt):
                cfp_path = alt
            else:
                raise FileNotFoundError(f"CFP image missing for case {sid}: {cfp_path}")

        oct_dir = os.path.join(case_dir, sid)
        if not os.path.isdir(oct_dir):
            raise FileNotFoundError(f"OCT B-scan folder missing for case {sid}: {oct_dir}")

        records.append(
            {
                "id": sid,
                "label": label,
                "class_name": GAMMA_CLASS_NAMES[label],
                "cfp_path": cfp_path,
                "oct_dir": oct_dir,
            }
        )
    return pd.DataFrame(records).sort_values("id").reset_index(drop=True)


def build_gamma_splits(
    meta_df: pd.DataFrame, n_splits: int = 5, seed: int = 42
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for train_idx, val_idx in skf.split(meta_df, meta_df["label"]):
        splits.append(
            (meta_df.iloc[train_idx].reset_index(drop=True), meta_df.iloc[val_idx].reset_index(drop=True))
        )
    return splits


class GAMMADataset(Dataset):
    """GAMMA Multi-Modality Dataset: 3D OCT B-scan Volume (256 slices) + 2D RGB CFP."""

    def __init__(
        self,
        df: pd.DataFrame,
        num_slices: int = 256,
        img_h: int = 256,
        img_w: int = 256,
        compression_mode: str = "sgcb",
        is_train: bool = True,
        cache_dir: Optional[str] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.num_slices = num_slices
        self.img_h = img_h
        self.img_w = img_w
        self.compression_mode = compression_mode
        self.is_train = is_train

        if cache_dir and len(cache_dir.strip()) > 0:
            cache_tag = "center3" if compression_mode == "center3" else "full"
            sub = f"gamma_{cache_tag}_s{num_slices}_{img_h}x{img_w}"
            self.cache_dir = os.path.join(cache_dir, sub)
            os.makedirs(self.cache_dir, exist_ok=True)
        else:
            self.cache_dir = None

    def _sample_indices(self, total_slices: int) -> np.ndarray:
        if self.compression_mode == "center3":
            c = total_slices // 2
            return np.array([max(0, c - 15), c, min(total_slices - 1, c + 15)], dtype=int)
        return np.linspace(0, total_slices - 1, self.num_slices, dtype=int)

    def _load_sample_uint8(self, row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        sid = row["id"]
        if self.cache_dir is not None:
            oct_cache = os.path.join(self.cache_dir, f"{sid}_oct.npy")
            cfp_cache = os.path.join(self.cache_dir, f"{sid}_cfp.npy")
            if os.path.exists(oct_cache) and os.path.exists(cfp_cache):
                return np.load(oct_cache), np.load(cfp_cache)

        cfp_bgr = cv2.imread(row["cfp_path"], cv2.IMREAD_COLOR)
        if cfp_bgr is None:
            raise RuntimeError(f"Failed to read CFP image: {row['cfp_path']}")
        cfp_rgb = cv2.cvtColor(cfp_bgr, cv2.COLOR_BGR2RGB)
        cfp_resized = cv2.resize(cfp_rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        cfp_chw = np.transpose(cfp_resized, (2, 0, 1)).copy()

        oct_dir = row["oct_dir"]
        files = [
            f for f in os.listdir(oct_dir)
            if f.lower().endswith((".jpg", ".png")) and _extract_slice_index(f) >= 0
        ]
        files.sort(key=_extract_slice_index)
        if not files:
            raise RuntimeError(f"No OCT B-scan slices found in {oct_dir}")

        indices = self._sample_indices(len(files))
        oct_vol = np.empty((len(indices), self.img_h, self.img_w), dtype=np.uint8)
        for out_i, src_i in enumerate(indices):
            img_gray = cv2.imread(os.path.join(oct_dir, files[src_i]), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                raise RuntimeError(f"Failed to read OCT slice: {os.path.join(oct_dir, files[src_i])}")
            oct_vol[out_i] = cv2.resize(img_gray, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        if self.cache_dir is not None:
            pid = os.getpid()
            oct_tmp = os.path.join(self.cache_dir, f"{sid}_oct.{pid}.tmp.npy")
            cfp_tmp = os.path.join(self.cache_dir, f"{sid}_cfp.{pid}.tmp.npy")
            np.save(oct_tmp, oct_vol)
            np.save(cfp_tmp, cfp_chw)
            os.replace(oct_tmp, oct_cache)
            os.replace(cfp_tmp, cfp_cache)

        return oct_vol, cfp_chw

    def _augment(self, oct_vol: torch.Tensor, cfp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(1).item() < 0.5:
            oct_vol = torch.flip(oct_vol, dims=[-1])
            cfp = torch.flip(cfp, dims=[-1])
        if torch.rand(1).item() < 0.5:
            oct_vol = torch.flip(oct_vol, dims=[0])
            cfp = torch.flip(cfp, dims=[-2])
        if torch.rand(1).item() < 0.5:
            max_z = max(1, int(self.img_h * 0.04))
            max_x = max(1, int(self.img_w * 0.04))
            dz = int(torch.randint(-max_z, max_z + 1, (1,)).item())
            dx = int(torch.randint(-max_x, max_x + 1, (1,)).item())
            oct_vol = torch.roll(oct_vol, shifts=(dz, dx), dims=(-2, -1))
        if torch.rand(1).item() < 0.5:
            max_y = max(1, int(self.img_h * 0.04))
            max_x = max(1, int(self.img_w * 0.04))
            dy = int(torch.randint(-max_y, max_y + 1, (1,)).item())
            dx = int(torch.randint(-max_x, max_x + 1, (1,)).item())
            cfp = torch.roll(cfp, shifts=(dy, dx), dims=(-2, -1))
        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.30 * torch.rand(1).item()
            shift = -0.05 + 0.10 * torch.rand(1).item()
            oct_vol = torch.clamp(oct_vol * scale + shift, 0.0, 1.0)
        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.30 * torch.rand(1).item()
            shift = -0.05 + 0.10 * torch.rand(1).item()
            cfp = torch.clamp(cfp * scale + shift, 0.0, 1.0)
        return oct_vol, cfp

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        oct_np, cfp_np = self._load_sample_uint8(row)
        oct_t = torch.from_numpy(oct_np).float().div_(255.0)
        cfp_t = torch.from_numpy(cfp_np).float().div_(255.0)
        if self.is_train:
            oct_t, cfp_t = self._augment(oct_t, cfp_t)
        return {
            "oct": oct_t,
            "cfp": cfp_t,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "id": row["id"],
        }
