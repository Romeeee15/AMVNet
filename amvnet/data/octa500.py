import os
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

OCTA500_CLASS_NAMES = ["NORMAL", "AMD", "DR", "Others"]


def map_disease_to_4class(disease_str: str) -> int:
    name = str(disease_str).strip().upper()
    if name == "NORMAL":
        return 0
    if name == "AMD":
        return 1
    if name == "DR":
        return 2
    return 3  # CNV, RVO, CSC, OTHERS -> Others


def load_octa500_metadata(data_root: str) -> pd.DataFrame:
    """Load and merge OCTA_3mm (200 subjects) and OCTA_6mm (300 subjects) labels into a 500-subject DataFrame."""
    records = []
    for fov, subdir, oct_h5, octa_h5 in [
        ("3mm", "OCTA_3mm", "OCT_3mm.h5", "OCTA_3mm.h5"),
        ("6mm", "OCTA_6mm", "OCT_6mm.h5", "OCTA_6mm.h5"),
    ]:
        xlsx_path = os.path.join(data_root, subdir, "Text labels.xlsx")
        if not os.path.exists(xlsx_path):
            raise FileNotFoundError(f"OCTA-500 label file not found: {xlsx_path}")
        df = pd.read_excel(xlsx_path)
        df.columns = [str(c).strip() for c in df.columns]
        for _, row in df.iterrows():
            sid = str(int(row["ID"]))
            raw_disease = str(row["Disease"]).strip().upper()
            label = map_disease_to_4class(raw_disease)
            records.append(
                {
                    "id": sid,
                    "fov": fov,
                    "raw_disease": raw_disease,
                    "label": label,
                    "oct_h5": os.path.join(data_root, "h5files", oct_h5),
                    "octa_h5": os.path.join(data_root, "h5files", octa_h5),
                    "strat_key": f"{fov}_{label}",
                }
            )
    return pd.DataFrame(records).sort_values("id").reset_index(drop=True)


def build_octa500_splits(
    meta_df: pd.DataFrame, protocol: str = "5fold", seed: int = 42
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Build subject-level disjoint splits:
      - '5fold': Stratified 5-fold cross-validation jointly stratified by (fov, 4-class label).
      - 'cross_fov_6to3': Train on all 300 6mm subjects and evaluate on all 200 3mm subjects.
    """
    if protocol == "cross_fov_6to3":
        train_df = meta_df[meta_df["fov"] == "6mm"].reset_index(drop=True)
        val_df = meta_df[meta_df["fov"] == "3mm"].reset_index(drop=True)
        return [(train_df, val_df)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = []
    for train_idx, val_idx in skf.split(meta_df, meta_df["strat_key"]):
        splits.append(
            (meta_df.iloc[train_idx].reset_index(drop=True), meta_df.iloc[val_idx].reset_index(drop=True))
        )
    return splits


def _resize_volume_slices(vol: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
    s_len = vol.shape[0]
    out = np.empty((s_len, img_h, img_w), dtype=np.uint8)
    for i in range(s_len):
        out[i] = cv2.resize(vol[i], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    return out


class OCTA500BscanDataset(Dataset):
    """
    Paired Co-Registered 3D OCT + OCTA B-scan Volume Dataset.
    - Uniformly samples L original B-scan slices along Y without interpolation.
    - Supports 'center3' mode (c-15, c, c+15) for sparse-slicing ablations and 2D baselines.
    - Optional atomic disk caching of resized uint8 volumes for fast multi-fold training.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        num_slices: int = 256,
        img_h: int = 256,
        img_w: int = 256,
        compression_mode: str = "asab",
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
            sub = f"octa500_{cache_tag}_s{num_slices}_{img_h}x{img_w}"
            self.cache_dir = os.path.join(cache_dir, sub)
            os.makedirs(self.cache_dir, exist_ok=True)
        else:
            self.cache_dir = None

        self._h5_handles: Dict[str, h5py.File] = {}

    def _get_h5(self, path: str) -> h5py.File:
        if path not in self._h5_handles:
            self._h5_handles[path] = h5py.File(path, "r")
        return self._h5_handles[path]

    def _sample_indices(self, total_slices: int) -> np.ndarray:
        if self.compression_mode == "center3":
            c = total_slices // 2
            return np.array([max(0, c - 15), c, min(total_slices - 1, c + 15)], dtype=int)
        return np.linspace(0, total_slices - 1, self.num_slices, dtype=int)

    def _load_pair_uint8(self, row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        sid = row["id"]
        if self.cache_dir is not None:
            oct_cache = os.path.join(self.cache_dir, f"{sid}_oct.npy")
            octa_cache = os.path.join(self.cache_dir, f"{sid}_octa.npy")
            if os.path.exists(oct_cache) and os.path.exists(octa_cache):
                return np.load(oct_cache), np.load(octa_cache)

        oct_ds = self._get_h5(row["oct_h5"])[sid]
        octa_ds = self._get_h5(row["octa_h5"])[sid]
        indices = self._sample_indices(oct_ds.shape[0])

        if len(indices) == len(np.unique(indices)):
            oct_vol = oct_ds[indices]
            octa_vol = octa_ds[indices]
        else:
            oct_vol = oct_ds[:][indices]
            octa_vol = octa_ds[:][indices]

        oct_resized = _resize_volume_slices(oct_vol, self.img_h, self.img_w)
        octa_resized = _resize_volume_slices(octa_vol, self.img_h, self.img_w)

        if self.cache_dir is not None:
            pid = os.getpid()
            oct_tmp = os.path.join(self.cache_dir, f"{sid}_oct.{pid}.tmp.npy")
            octa_tmp = os.path.join(self.cache_dir, f"{sid}_octa.{pid}.tmp.npy")
            np.save(oct_tmp, oct_resized)
            np.save(octa_tmp, octa_resized)
            os.replace(oct_tmp, oct_cache)
            os.replace(octa_tmp, octa_cache)

        return oct_resized, octa_resized

    def _synchronized_augment(
        self, oct_vol: torch.Tensor, octa_vol: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(1).item() < 0.5:
            oct_vol = torch.flip(oct_vol, dims=[-1])
            octa_vol = torch.flip(octa_vol, dims=[-1])

        if torch.rand(1).item() < 0.5:
            oct_vol = torch.flip(oct_vol, dims=[0])
            octa_vol = torch.flip(octa_vol, dims=[0])

        if torch.rand(1).item() < 0.5:
            max_z = max(1, int(self.img_h * 0.04))
            max_x = max(1, int(self.img_w * 0.04))
            dz = int(torch.randint(-max_z, max_z + 1, (1,)).item())
            dx = int(torch.randint(-max_x, max_x + 1, (1,)).item())
            oct_vol = torch.roll(oct_vol, shifts=(dz, dx), dims=(-2, -1))
            octa_vol = torch.roll(octa_vol, shifts=(dz, dx), dims=(-2, -1))

        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.30 * torch.rand(1).item()
            shift = -0.05 + 0.10 * torch.rand(1).item()
            oct_vol = torch.clamp(oct_vol * scale + shift, 0.0, 1.0)
        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.30 * torch.rand(1).item()
            octa_vol = torch.clamp(octa_vol * scale, 0.0, 1.0)

        return oct_vol, octa_vol

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        oct_np, octa_np = self._load_pair_uint8(row)

        oct_t = torch.from_numpy(oct_np).float().div_(255.0)
        octa_t = torch.from_numpy(octa_np).float().div_(255.0)

        if self.is_train:
            oct_t, octa_t = self._synchronized_augment(oct_t, octa_t)

        return {
            "oct": oct_t,
            "octa": octa_t,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "id": row["id"],
            "fov": row["fov"],
        }

    def __del__(self):
        for f in self._h5_handles.values():
            try:
                f.close()
            except Exception:
                pass
