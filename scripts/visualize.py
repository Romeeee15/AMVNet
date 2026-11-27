"""
Standard Result Visualization Script for AMVNet and Baselines.
Automatically generates publication-ready figures from completed experiment outputs:
  1. Grouped Bar Chart comparing AMVNet vs. Baselines across primary metrics
  2. Normalized Confusion Matrix heatmap (aggregated across 5 folds)
  3. Multi-Metric Radar Chart comparing AMVNet against top baselines
"""
import argparse
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from amvnet.data import GAMMA_CLASS_NAMES, OCTA500_CLASS_NAMES
from amvnet.utils import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize AMVNet and baseline metrics (bar chart, confusion matrix, radar chart)")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, required=True, choices=["octa500", "gamma"])
    return parser.parse_args()


def _parse_mean(val_str: str) -> float:
    try:
        return float(str(val_str).split("±")[0].strip())
    except Exception:
        return float("nan")


def _load_summary_records(output_root: str, dataset: str) -> pd.DataFrame:
    frames = []
    for sub, prefix in [(f"baselines_{dataset}", ""), (f"amvnet_{dataset}", "")]:
        csv_path = os.path.join(output_root, sub, f"summary_{dataset}.csv")
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def plot_metric_bar_chart(df: pd.DataFrame, metrics: List[str], out_path: str, title: str, dpi: int = 300):
    names = df["experiment"].tolist()
    x = np.arange(len(names))
    width = 0.8 / max(1, len(metrics))

    fig, ax = plt.subplots(figsize=(max(9, len(names) * 1.15), 5.2))
    palette = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

    for i, m in enumerate(metrics):
        vals = [_parse_mean(v) for v in df[m]]
        offset = (i - (len(metrics) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=m, color=palette[i % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_radar_chart(df: pd.DataFrame, metrics: List[str], out_path: str, title: str, dpi: int = 300):
    # Plot AMVNet + top 4 baselines by Macro_F1
    df = df.copy()
    df["_sort"] = df["Macro_F1"].apply(_parse_mean)
    df = df.sort_values("_sort", ascending=False).head(5)

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    colors = ["#DC2626", "#2563EB", "#10B981", "#F59E0B", "#7C3AED"]

    for idx, (_, row) in enumerate(df.iterrows()):
        vals = [_parse_mean(row[m]) for m in metrics]
        vals += vals[:1]
        lw = 2.6 if "AMVNet" in str(row["experiment"]) else 1.5
        alpha = 0.22 if "AMVNet" in str(row["experiment"]) else 0.08
        ax.plot(angles, vals, linewidth=lw, label=row["experiment"], color=colors[idx % len(colors)])
        ax.fill(angles, vals, alpha=alpha, color=colors[idx % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylim(0.4, 1.0)
    ax.set_title(title, fontsize=13, fontweight="bold", y=1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(amvnet_dir: str, class_names: List[str], out_path: str, title: str, dpi: int = 300):
    if not os.path.isdir(amvnet_dir):
        return
    # Pick primary AMVNet folder
    candidates = [d for d in sorted(os.listdir(amvnet_dir)) if os.path.isdir(os.path.join(amvnet_dir, d))]
    if not candidates:
        return
    exp_dir = os.path.join(amvnet_dir, candidates[0])
    cm_total = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    found = False
    for fidx in range(5):
        mp = os.path.join(exp_dir, f"fold_{fidx}", "best_metrics.json")
        if os.path.isfile(mp):
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "confusion_matrix" in data:
                cm_total += np.array(data["confusion_matrix"], dtype=np.int64)
                found = True
    if not found:
        return

    cm_norm = cm_total.astype(np.float64) / np.maximum(cm_total.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i, j]*100:.1f}%\n({cm_total[i, j]})", ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    output_root = cfg["paths"]["output_root"]
    vis_dir = os.path.join(output_root, f"visualizations_{args.dataset}")
    os.makedirs(vis_dir, exist_ok=True)
    dpi = int(cfg["visualization"].get("dpi", 300))
    fmt = cfg["visualization"].get("format", "png")

    class_names = OCTA500_CLASS_NAMES if args.dataset == "octa500" else GAMMA_CLASS_NAMES
    metrics = ["ACC", "BA", "Macro_F1", "MCC", "mAUC"] if args.dataset == "octa500" else ["ACC", "Kappa", "QWK", "BA", "Macro_F1", "MCC"]

    df = _load_summary_records(output_root, args.dataset)
    if not df.empty:
        plot_metric_bar_chart(
            df, metrics, os.path.join(vis_dir, f"{args.dataset}_metrics_bar.{fmt}"),
            f"Performance Comparison on {args.dataset.upper()}", dpi=dpi,
        )
        plot_radar_chart(
            df, metrics, os.path.join(vis_dir, f"{args.dataset}_metrics_radar.{fmt}"),
            f"Multi-Metric Radar Comparison ({args.dataset.upper()})", dpi=dpi,
        )
        print(f"[VIS] Saved bar & radar charts to {vis_dir}")
    else:
        print(f"[VIS] No summary CSVs found under {output_root} for {args.dataset}; skipping bar/radar plots.")

    plot_confusion_matrix(
        os.path.join(output_root, f"amvnet_{args.dataset}"),
        class_names,
        os.path.join(vis_dir, f"{args.dataset}_amvnet_confusion_matrix.{fmt}"),
        f"AMVNet 5-Fold Confusion Matrix ({args.dataset.upper()})",
        dpi=dpi,
    )
    print(f"[VIS] Finished visualization pipeline for {args.dataset.upper()} -> {vis_dir}")


if __name__ == "__main__":
    main()
