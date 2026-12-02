import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from amvnet.data import (
    GAMMA_CLASS_NAMES,
    GAMMADataset,
    OCTA500_CLASS_NAMES,
    OCTA500BscanDataset,
    build_gamma_splits,
    build_octa500_splits,
    load_gamma_metadata,
    load_octa500_metadata,
)
from amvnet.models import AMVNet, AMVNetGamma
from amvnet.utils import compute_classification_metrics, load_config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train AMVNet on OCTA-500 or GAMMA using configs/config.yaml")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, required=True, choices=["octa500", "gamma"])
    parser.add_argument("--protocol", type=str, default="5fold", choices=["5fold", "cross_fov_6to3"])
    parser.add_argument("--exp_name", type=str, default="")
    parser.add_argument("--aggregation_mode", type=str, default="", choices=["", "asab", "asab_no_weighting", "mean", "center3"])
    parser.add_argument("--fusion_mode", type=str, default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    return parser.parse_args()


def compute_inverse_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(np.float64), 1.0)
    inv = 1.0 / counts
    return torch.tensor(inv / inv.sum() * num_classes, dtype=torch.float32)


def make_warmup_cosine_scheduler(optimizer, total_epochs: int, warmup_epochs: int = 5):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, grad_clip, second_key: str) -> float:
    model.train()
    total_loss, total_samples = 0.0, 0
    for batch in loader:
        x1 = batch["oct"].to(device, non_blocking=True)
        x2 = batch[second_key].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits, _ = model(x1, x2)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, use_amp, class_names: List[str], second_key: str, include_kappa: bool):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_labels, all_probs, all_ids = [], [], []
    for batch in loader:
        x1 = batch["oct"].to(device, non_blocking=True)
        x2 = batch[second_key].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits, _ = model(x1, x2)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_ids.extend(batch["id"])

    y_true = np.concatenate(all_labels, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    metrics = compute_classification_metrics(y_true, y_prob, class_names=class_names, include_kappa=include_kappa)
    metrics["loss"] = total_loss / max(1, total_samples)
    return metrics, y_true, y_prob, all_ids


def summarize_experiments(parent_dir: str, dataset_name: str):
    if not os.path.isdir(parent_dir):
        return
    class_names = OCTA500_CLASS_NAMES if dataset_name == "octa500" else GAMMA_CLASS_NAMES
    metric_keys = (
        ["ACC", "BA", "Macro_F1", "MCC", "mAUC"]
        if dataset_name == "octa500"
        else ["ACC", "Kappa", "QWK", "BA", "Macro_F1", "MCC", "mAUC"]
    )
    rows = []
    for name in sorted(os.listdir(parent_dir)):
        exp_dir = os.path.join(parent_dir, name)
        if not os.path.isdir(exp_dir):
            continue
        fold_metrics = []
        for fidx in range(5):
            mp = os.path.join(exp_dir, f"fold_{fidx}", "best_metrics.json")
            if os.path.isfile(mp):
                with open(mp, "r", encoding="utf-8") as f:
                    fold_metrics.append(json.load(f))
        if not fold_metrics:
            continue
        row = {"experiment": name, "n_folds": len(fold_metrics)}
        for k in metric_keys:
            vals = [m[k] for m in fold_metrics if k in m and not np.isnan(m[k])]
            row[k] = f"{np.mean(vals):.4f} ± {np.std(vals, ddof=0):.4f}" if vals else "N/A"
        for cname in class_names:
            vals = [m["per_class"][cname]["f1"] for m in fold_metrics if "per_class" in m and cname in m["per_class"]]
            row[f"F1_{cname}"] = f"{np.mean(vals):.4f} ± {np.std(vals, ddof=0):.4f}" if vals else "N/A"
        rows.append(row)

    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(parent_dir, f"summary_{dataset_name}.csv"), index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    with open(os.path.join(parent_dir, f"summary_{dataset_name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    cfg = load_config(args.config)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["experiment"]["gpu_id"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agg_mode = args.aggregation_mode or cfg["model"].get("aggregation_mode", cfg["model"].get("compression_mode", "asab"))
    if args.dataset == "octa500":
        fusion_mode = args.fusion_mode or cfg["model"]["fusion_mode"]
        data_root = cfg["paths"]["octa500_root"]
        class_names = OCTA500_CLASS_NAMES
        num_classes, second_key, include_kappa = 4, "octa", False
    else:
        fusion_mode = args.fusion_mode or cfg["model"]["gamma_fusion_mode"]
        data_root = cfg["paths"]["gamma_root"]
        class_names = GAMMA_CLASS_NAMES
        num_classes, second_key, include_kappa = 3, "cfp", True

    epochs = args.epochs if args.epochs > 0 else int(cfg["training"]["epochs"])
    batch_size = args.batch_size if args.batch_size > 0 else int(cfg["training"]["batch_size"])
    exp_name = args.exp_name or f"AMVNet_{args.protocol}_{agg_mode}_{fusion_mode}"

    parent_out = os.path.join(cfg["paths"]["output_root"], f"amvnet_{args.dataset}")
    exp_dir = os.path.join(parent_out, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    seed = int(cfg["experiment"]["seed"])
    if args.dataset == "octa500":
        meta_df = load_octa500_metadata(data_root)
        splits = build_octa500_splits(meta_df, protocol=args.protocol, seed=seed)
        target_folds = [0] if args.protocol == "cross_fov_6to3" else cfg["data"]["folds"]
    else:
        meta_df = load_gamma_metadata(data_root)
        splits = build_gamma_splits(meta_df, n_splits=5, seed=seed)
        target_folds = cfg["data"]["folds"]

    all_fold_results: List[Dict] = []
    for fold_idx in target_folds:
        fold_dir = os.path.join(exp_dir, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        metrics_path = os.path.join(fold_dir, "best_metrics.json")

        if os.path.isfile(metrics_path):
            print(f"[SKIP FOLD] {exp_name} Fold {fold_idx} already completed.")
            with open(metrics_path, "r", encoding="utf-8") as f:
                all_fold_results.append(json.load(f))
            continue

        seed_everything(seed + fold_idx)
        train_df, val_df = splits[fold_idx]

        ds_cls = OCTA500BscanDataset if args.dataset == "octa500" else GAMMADataset
        train_ds = ds_cls(
            train_df, num_slices=cfg["data"]["num_slices"], img_h=cfg["data"]["img_h"], img_w=cfg["data"]["img_w"],
            compression_mode=agg_mode, is_train=True, cache_dir=cfg["paths"]["cache_dir"],
        )
        val_ds = ds_cls(
            val_df, num_slices=cfg["data"]["num_slices"], img_h=cfg["data"]["img_h"], img_w=cfg["data"]["img_w"],
            compression_mode=agg_mode, is_train=False, cache_dir=cfg["paths"]["cache_dir"],
        )

        nw = int(cfg["experiment"]["num_workers"])
        lkw = dict(num_workers=nw, pin_memory=True)
        if nw > 0:
            lkw["persistent_workers"] = True
            lkw["prefetch_factor"] = 2
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **lkw)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **lkw)

        model_cls = AMVNet if args.dataset == "octa500" else AMVNetGamma
        model = model_cls(
            num_classes=num_classes,
            backbone=cfg["model"]["backbone"],
            pretrained_path=cfg["paths"].get("convnext_tiny_weights", ""),
            use_torchvision_pretrained=bool(cfg["paths"].get("use_torchvision_pretrained", True)),
            group_size=int(cfg["data"]["group_size"]),
            embed_dim=int(cfg["model"]["embed_dim"]),
            num_heads=int(cfg["model"]["num_heads"]),
            dropout=float(cfg["model"]["dropout"]),
            aggregation_mode=agg_mode,
            fusion_mode=fusion_mode,
        ).to(device)

        class_weights = compute_inverse_class_weights(train_df["label"].values, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(cfg["training"]["label_smoothing"]))
        optimizer = torch.optim.AdamW(
            model.get_param_groups(float(cfg["training"]["lr_backbone"]), float(cfg["training"]["lr_head"])),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=5)
        use_amp = bool(cfg["experiment"]["use_amp"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

        best_p, best_s, best_epoch, best_metrics, best_preds_df = -2.0, -2.0, -1, None, None
        print(f"\n========== [{args.dataset.upper()}] {exp_name} | Fold {fold_idx} | Train={len(train_df)}, Val={len(val_df)} ==========")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, use_amp,
                float(cfg["training"]["grad_clip"]), second_key,
            )
            scheduler.step()
            val_metrics, y_true, y_prob, val_ids = evaluate_loader(
                model, val_loader, criterion, device, use_amp, class_names, second_key, include_kappa
            )
            dt = time.time() - t0

            primary = val_metrics["BA"] if args.dataset == "octa500" else val_metrics["Kappa"]
            secondary = val_metrics["Macro_F1"] if args.dataset == "octa500" else val_metrics["BA"]
            improved = (primary > best_p) or (abs(primary - best_p) < 1e-6 and secondary > best_s)

            if improved:
                best_p, best_s, best_epoch, best_metrics = primary, secondary, epoch, val_metrics
                torch.save(
                    {"epoch": epoch, "model_state": model.state_dict(), "metrics": val_metrics},
                    os.path.join(fold_dir, "best_model.pth"),
                )
                pred_dict = {"id": val_ids, "y_true": y_true, "y_pred": np.argmax(y_prob, axis=1)}
                for ci, cname in enumerate(class_names):
                    pred_dict[f"p_{cname}"] = y_prob[:, ci]
                best_preds_df = pd.DataFrame(pred_dict)

            if epoch == 1 or epoch % 10 == 0 or improved:
                mark = " *BEST*" if improved else ""
                print(
                    f"[Fold {fold_idx} | Ep {epoch:03d}/{epochs}] tr={tr_loss:.4f} val={val_metrics['loss']:.4f} | "
                    f"ACC={val_metrics['ACC']:.4f} BA={val_metrics['BA']:.4f} F1={val_metrics['Macro_F1']:.4f} "
                    f"MCC={val_metrics['MCC']:.4f} mAUC={val_metrics['mAUC']:.4f} ({dt:.1f}s){mark}"
                )

        best_metrics["best_epoch"] = best_epoch
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(best_metrics, f, indent=2)
        if best_preds_df is not None:
            best_preds_df.to_csv(os.path.join(fold_dir, "best_predictions.csv"), index=False)

        all_fold_results.append(best_metrics)
        summarize_experiments(parent_out, args.dataset)

    with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"exp_name": exp_name, "dataset": args.dataset, "folds": all_fold_results}, f, indent=2)
    summarize_experiments(parent_out, args.dataset)
    print(f"[DONE] {exp_name} summary written to {parent_out}")


if __name__ == "__main__":
    main()
