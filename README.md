# AMVNet: Asymmetric Multi-modal Volumetric Network for 3D OCT/OCTA Retinal Disease Classification

Official PyTorch implementation of **AMVNet** (*Asymmetric Multi-modal Volumetric Network*), an end-to-end, segmentation-free **3D B-scan Modeling** framework for multi-modal retinal disease classification on **OCTA-500** and **GAMMA**.

---

## Overall Architecture

<p align="center">
  <img src="assets/AMVNet_architecture.png" alt="AMVNet Overall Architecture" width="95%" />
</p>

*Figure: Overview of the Asymmetric Multi-modal Volumetric Network (**AMVNet**), comprising the Slice-Group Compression Block (**SGCB**), the Asymmetric Spatial Fusion Block (**ASFB**), and volume-level **Gated MIL Pooling**. A high-resolution vector PDF is also provided in [AMVNet.pdf](AMVNet.pdf).*

---

## Highlights

- **Direct 3D B-scan Modeling**: Avoids fragile retinal layer segmentation and 2D *En-face* projection, eliminating *Segmentation & Projection Artifacts* while preserving *Retinal Layer Structure*.
- **Slice-Group Compression Block (SGCB)**: Resolves the *Volume Representation Trade-off* (*Inter-Slice Redundancy vs. Lesion Coverage*) via *Inter-Slice Coherence Estimation*, *Modality-Differentiated Projection*, and zero-initialized *Residual Refinement*.
- **Asymmetric Spatial Fusion Block (ASFB)**: Addresses *Structural-Vascular Asymmetry* via Stage 1 (*Anatomical Rectification*: *Structural Prior Mask* + *Z-Axis Cross-Attention*) and Stage 2 (*Selective Vascular Injection*), plus a cross-view generalization (`CrossViewASFB`) for unregistered 3D OCT + 2D CFP data.
- **Reproducible Benchmark Suite**: Includes standardized input adapters for 8 open-source baseline models (`TwoStreamCNN`, `TCMN`, `MultiModalNet`, `ResNet3D18`, `R2Plus1D18`, `DenseNet3D121`, `MMTM`, `SwinCrossAttn`) under identical 5-fold cross-validation protocols.

---

## Repository Structure

```text
AMVNet/
├── configs/
│   └── config.yaml              # Single central configuration for all paths & hyperparameters
├── amvnet/
│   ├── data/                    # OCTA-500 (3D OCT + 3D OCTA) & GAMMA (3D OCT + 2D CFP) loaders
│   ├── models/
│   │   ├── sgcb.py              # Slice-Group Compression Block (SGCB) & ablation variants
│   │   ├── asfb.py              # Asymmetric Spatial Fusion Block (ASFB) & ablation variants
│   │   ├── amvnet.py            # Full AMVNet with Gated MIL Pooling
│   │   └── amvnet_gamma.py      # AMVNetGamma with CrossViewASFB
│   ├── baselines/               # 8 open-source baselines x 2 datasets (16 adapted models)
│   └── utils/                   # Config loader, deterministic seeding, unified metrics
├── scripts/
│   ├── train.py                 # AMVNet training (5-fold CV, Cross-FOV, ablations)
│   ├── train_baselines.py       # Adapted open-source baselines training
│   ├── evaluate.py              # Standalone evaluation script
│   └── visualize.py             # Bar charts, multi-metric radar charts & confusion matrices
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
# Run the complete pipeline (AMVNet + 8 adapted baselines + evaluation + visualization)
bash run_all.sh

# Train, evaluate, and visualize AMVNet only
bash run_all.sh amvnet

# Evaluate released checkpoints and generate figures
bash run_all.sh eval

# Generate performance bar charts, radar charts, and confusion matrices from existing outputs
bash run_all.sh visualize
```

### Ablation Examples

```bash
# w/o SGCB (Mean pooling)
python3 scripts/train.py --config configs/config.yaml --dataset octa500 --compression_mode mean --exp_name AMVNet_wo_SGCB_Mean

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
