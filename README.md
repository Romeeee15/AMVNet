# AMVNet: Asymmetric Multi-modal Volumetric Network for 3D OCT/OCTA Retinal Disease Classification

Official PyTorch implementation of **AMVNet** (*Asymmetric Multi-modal Volumetric Network*), an end-to-end, segmentation-free **3D B-scan Modeling** framework for multi-modal retinal disease classification on **OCTA-500** and **GAMMA**.

---

## Overall Architecture

<p align="center">
  <img src="assets/AMVNet_architecture.png" alt="AMVNet Overall Architecture" width="95%" />
</p>

*Figure: Overview of the Asymmetric Multi-modal Volumetric Network (**AMVNet**), comprising the Adaptive Slice-Group Aggregation Block (**ASAB**) and the Asymmetric Spatial Fusion Block (**ASFB**). A high-resolution vector PDF is also provided in [AMVNet.pdf](AMVNet.pdf).*

---

## Highlights

- **Direct 3D B-scan Modeling**: Avoids fragile retinal layer segmentation and 2D *En-face* projection, eliminating *Segmentation & Projection Artifacts* while preserving *Retinal Layer Structure*.
- **Adaptive Slice-Group Aggregation Block (ASAB)**: Resolves the *Volume Representation Trade-off* (*Inter-Slice Redundancy vs. Lesion Coverage*) via *Context-aware voxel-wise weighting*, *Modality-specific projection*, and zero-initialized *Residual Refinement*.
- **Asymmetric Spatial Fusion Block (ASFB)**: Addresses *Structural-Vascular Asymmetry* via Stage 1 (*Anatomical Rectification*: *Structural Prior Mask* + *Z-Axis Cross-Attention*) and Stage 2 (*Selective Integration*), plus a cross-view generalization (`CrossViewASFB`) for unregistered 3D OCT + 2D CFP data.

---

## Repository Structure

```text
AMVNet/
├── assets/
│   └── AMVNet_architecture.png  # High-resolution architecture diagram
├── configs/
│   └── config.yaml              # Single central configuration for all paths & hyperparameters
├── amvnet/
│   ├── data/                    # OCTA-500 (3D OCT + 3D OCTA) & GAMMA (3D OCT + 2D CFP) loaders
│   ├── models/
│   │   ├── asab.py              # Adaptive Slice-Group Aggregation Block (ASAB) & ablation variants
│   │   ├── asfb.py              # Asymmetric Spatial Fusion Block (ASFB) & ablation variants
│   │   ├── amvnet.py            # Full AMVNet with Gated MIL Pooling
│   │   └── amvnet_gamma.py      # AMVNetGamma with CrossViewASFB
│   └── utils/                   # Config loader, deterministic seeding, unified metrics
├── scripts/
│   ├── train.py                 # AMVNet training (5-fold CV, Cross-FOV, ablations)
│   ├── evaluate.py              # Standalone evaluation script
│   └── visualize.py             # Bar charts, multi-metric radar charts & confusion matrices
├── AMVNet.pdf                   # Vector architecture figure
└── run_all.sh                   # One-click full pipeline script
```

---

## Installation

```bash
conda create -n amvnet python=3.10 -y
conda activate amvnet
pip install -r requirements.txt
```

---

## Data Preparation & Configuration

Edit **only** `configs/config.yaml` to set your local dataset roots (`octa500_root`, `gamma_root`), cache directory, GPU index, and output folder:

```yaml
paths:
  octa500_root: "./data/OCTA-500"
  gamma_root: "./data/GAMMA"
  cache_dir: "./cache"
  output_root: "./outputs"
```

Expected dataset layouts:
- **OCTA-500**: `OCTA_3mm/Text labels.xlsx`, `OCTA_6mm/Text labels.xlsx`, `h5files/{OCT_3mm,OCTA_3mm,OCT_6mm,OCTA_6mm}.h5`.
- **GAMMA**: `glaucoma_grading_training_GT.xlsx` and `multi-modality_images/0001..0100/`.

---

## Quick Start (One-Click Pipeline)

```bash
# Run the complete AMVNet pipeline (Train -> Evaluate -> Visualize)
bash run_all.sh

# Train AMVNet only (OCTA-500 & GAMMA 5-fold CV)
bash run_all.sh train

# Evaluate released checkpoints and generate figures
bash run_all.sh eval

# Generate performance bar charts, radar charts, and confusion matrices from existing outputs
bash run_all.sh visualize
```

### Ablation & Generalization Examples

```bash
# w/o Context-aware voxel-wise weighting (W_g = 1)
python3 scripts/train.py --config configs/config.yaml --dataset octa500 --aggregation_mode asab_no_weighting --exp_name AMVNet_wo_Weighting

# w/o ASAB (Mean pooling)
python3 scripts/train.py --config configs/config.yaml --dataset octa500 --aggregation_mode mean --exp_name AMVNet_wo_ASAB_Mean

# w/o ASFB (Concatenation)
python3 scripts/train.py --config configs/config.yaml --dataset octa500 --fusion_mode concat --exp_name AMVNet_wo_ASFB_Concat

# Cross-FOV Generalization (6mm -> 3mm)
python3 scripts/train.py --config configs/config.yaml --dataset octa500 --protocol cross_fov_6to3 --exp_name AMVNet_CrossFOV_6to3
```

---

## Pretrained Weights

Pretrained 5-fold checkpoints for **AMVNet** on OCTA-500 and GAMMA will be released via GitHub Releases upon paper acceptance.

---

## License

This project is released under the [MIT License](LICENSE).
