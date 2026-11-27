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

from amvnet.baselines import BASELINE_MODELS, load_baseline_model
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
from amvnet.utils import compute_classification_metrics, load_config, seed_everything
from scripts.train import compute_inverse_class_weights, evaluate_loader, make_warmup_cosine_scheduler, summarize_experiments, train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train adapted open-source baselines on OCTA-500 or GAMMA")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, required=True, choices=["octa500", "gamma"])
    parser.add_argument("--model", type=str, required=True, choices=BASELINE_MODELS)
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["experiment"]["gpu_id"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_tag = "OCTA" if args.dataset == "octa500" else "GAMMA"
    num_classes = 4 if args.dataset == "octa500" else 3
    pretrained_dir = cfg["paths"].get("pretrained_dir", "")
    use_tv = bool(cfg["paths"].get("use_torchvision_pretrained", True))

    if args.smoke_test:
        model = load_baseline_model(args.model, dataset_tag, num_classes, pretrained_dir, use_tv).to(device).eval()
        with torch.no_grad():
            x1 = torch.randn(2, 256, 256, 256, device=device)
            x2 = torch.randn(2, 256, 256, 256, device=device) if dataset_tag == "OCTA" else torch.randn(2, 3, 256, 256, device=device)
            logits, _ = model(x1, x2)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[SMOKE OK] {args.model}-{dataset_tag} | params={n_params:.2f}M | out={tuple(logits.shape)}")
        return

    parent_out = os.path.join(cfg["paths"]["output_root"], f"baselines_{args.dataset}")
    exp_dir = os.path.join(parent_out, args.model)
    os.makedirs(exp_dir, exist_ok=True)

    seed = int(cfg["experiment"]["seed"])
    epochs = int(cfg["baselines"]["epochs"])
    batch_size = 4 if args.model in ("TCMN", "DenseNet3D121", "MultiModalNet") else 8

    if args.dataset == "octa500":
        meta_df = load_octa500_metadata(cfg["paths"]["octa500_root"])
        splits = build_octa500_splits(meta_df, protocol="5fold", seed=seed)
        class_names, second_key, include_kappa = OCTA500_CLASS_NAMES, "octa", False
    else:
        meta_df = load_gamma_metadata(cfg["paths"]["gamma_root"])
        splits = build_gamma_splits(meta_df, n_splits=5, seed=seed)
        class_names, second_key, include_kappa = GAMMA_CLASS_NAMES, "cfp", True

    center3_only = {"TwoStreamCNN", "MMTM", "SwinCrossAttn"}
    if args.dataset == "gamma":
        center3_only.add("MultiModalNet")
    ds_comp_mode = "center3" if args.model in center3_only else "sgcb"

    all_fold_results: List[Dict] = []
    for fold_idx in cfg["data"]["folds"]:
        fold_dir = os.path.join(exp_dir, f"fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        metrics_path = os.path.join(fold_dir, "best_metrics.json")

        if os.path.isfile(metrics_path):
            print(f"[SKIP FOLD] {args.model} ({args.dataset}) Fold {fold_idx} already completed.")
            with open(metrics_path, "r", encoding="utf-8") as f:
                all_fold_results.append(json.load(f))
            continue

        seed_everything(seed + fold_idx)
        train_df, val_df = splits[fold_idx]
        ds_cls = OCTA500BscanDataset if args.dataset == "octa500" else GAMMADataset
        train_ds = ds_cls(
            train_df, num_slices=cfg["data"]["num_slices"], img_h=cfg["data"]["img_h"], img_w=cfg["data"]["img_w"],
            compression_mode=ds_comp_mode, is_train=True, cache_dir=cfg["paths"]["cache_dir"],
        )
        val_ds = ds_cls(
            val_df, num_slices=cfg["data"]["num_slices"], img_h=cfg["data"]["img_h"], img_w=cfg["data"]["img_w"],
            compression_mode=ds_comp_mode, is_train=False, cache_dir=cfg["paths"]["cache_dir"],
        )

        nw = int(cfg["experiment"]["num_workers"])
        lkw = dict(num_workers=nw, pin_memory=True)
        if nw > 0:
            lkw["persistent_workers"] = True
            lkw["prefetch_factor"] = 2
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **lkw)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **lkw)

        model = load_baseline_model(args.model, dataset_tag, num_classes, pretrained_dir, use_tv).to(device)
        class_weights = compute_inverse_class_weights(train_df["label"].values, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(cfg["training"]["label_smoothing"]))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(cfg["baselines"]["lr"]), weight_decay=float(cfg["baselines"]["weight_decay"])
        )
        scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=5)
        use_amp = bool(cfg["experiment"]["use_amp"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

        best_p, best_s, best_epoch, best_metrics, best_preds_df = -2.0, -2.0, -1, None, None
        print(f"\n========== [BASELINE {args.dataset.upper()}] {args.model} | Fold {fold_idx} ==========")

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
                    f"ACC={val_metrics['ACC']:.4f} BA={val_metrics['BA']:.4f} F1={val_metrics['Macro_F1']:.4f} ({dt:.1f}s){mark}"
                )

        best_metrics["best_epoch"] = best_epoch
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(best_metrics, f, indent=2)
        if best_preds_df is not None:
            best_preds_df.to_csv(os.path.join(fold_dir, "best_predictions.csv"), index=False)

        all_fold_results.append(best_metrics)
        summarize_experiments(parent_out, args.dataset)

    with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "dataset": args.dataset, "folds": all_fold_results}, f, indent=2)
    summarize_experiments(parent_out, args.dataset)


if __name__ == "__main__":
    main()
