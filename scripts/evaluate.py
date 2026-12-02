import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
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
from amvnet.utils import compute_classification_metrics, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained AMVNet checkpoints across folds")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, required=True, choices=["octa500", "gamma"])
    parser.add_argument("--protocol", type=str, default="5fold", choices=["5fold", "cross_fov_6to3"])
    parser.add_argument("--ckpt_dir", type=str, default="", help="Directory containing fold_0..4/best_model.pth or amvnet_<ds>_fold0..4.pth")
    parser.add_argument("--out_dir", type=str, default="")
    return parser.parse_args()


def _find_fold_ckpt(ckpt_dir: str, dataset: str, fold_idx: int) -> str:
    candidates = [
        os.path.join(ckpt_dir, f"fold_{fold_idx}", "best_model.pth"),
        os.path.join(ckpt_dir, f"amvnet_{dataset}_fold{fold_idx}.pth"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Checkpoint not found for fold {fold_idx} in {ckpt_dir}")


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_config(args.config)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["experiment"]["gpu_id"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed = int(cfg["experiment"]["seed"])
    agg_mode = cfg["model"].get("aggregation_mode", cfg["model"].get("compression_mode", "asab"))
    if args.dataset == "octa500":
        fusion_mode = cfg["model"]["fusion_mode"]
        meta_df = load_octa500_metadata(cfg["paths"]["octa500_root"])
        splits = build_octa500_splits(meta_df, protocol=args.protocol, seed=seed)
        target_folds = [0] if args.protocol == "cross_fov_6to3" else cfg["data"]["folds"]
        class_names, num_classes, second_key, include_kappa = OCTA500_CLASS_NAMES, 4, "octa", False
        default_ckpt = os.path.join(cfg["paths"]["output_root"], "amvnet_octa500", f"AMVNet_{args.protocol}_{agg_mode}_{fusion_mode}")
    else:
        fusion_mode = cfg["model"]["gamma_fusion_mode"]
        meta_df = load_gamma_metadata(cfg["paths"]["gamma_root"])
        splits = build_gamma_splits(meta_df, n_splits=5, seed=seed)
        target_folds = cfg["data"]["folds"]
        class_names, num_classes, second_key, include_kappa = GAMMA_CLASS_NAMES, 3, "cfp", True
        default_ckpt = os.path.join(cfg["paths"]["output_root"], "amvnet_gamma", f"AMVNet_5fold_{agg_mode}_{fusion_mode}")

    ckpt_dir = args.ckpt_dir or (default_ckpt if os.path.isdir(default_ckpt) else cfg["paths"]["checkpoint_dir"])
    out_dir = args.out_dir or os.path.join(cfg["paths"]["output_root"], f"eval_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    fold_results = []
    all_preds_rows = []
    for fold_idx in target_folds:
        ckpt_path = _find_fold_ckpt(ckpt_dir, args.dataset, fold_idx)
        _, val_df = splits[fold_idx]
        ds_cls = OCTA500BscanDataset if args.dataset == "octa500" else GAMMADataset
        val_ds = ds_cls(
            val_df, num_slices=cfg["data"]["num_slices"], img_h=cfg["data"]["img_h"], img_w=cfg["data"]["img_w"],
            compression_mode=agg_mode, is_train=False, cache_dir=cfg["paths"]["cache_dir"],
        )
        val_loader = DataLoader(val_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, num_workers=int(cfg["experiment"]["num_workers"]))

        model_cls = AMVNet if args.dataset == "octa500" else AMVNetGamma
        model = model_cls(
            num_classes=num_classes,
            backbone=cfg["model"]["backbone"],
            pretrained_path="",
            use_torchvision_pretrained=False,
            group_size=int(cfg["data"]["group_size"]),
            embed_dim=int(cfg["model"]["embed_dim"]),
            num_heads=int(cfg["model"]["num_heads"]),
            dropout=float(cfg["model"]["dropout"]),
            aggregation_mode=agg_mode,
            fusion_mode=fusion_mode,
        ).to(device)

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"] if "model_state" in state else state, strict=True)
        model.eval()

        y_trues, y_probs, ids = [], [], []
        for batch in val_loader:
            x1 = batch["oct"].to(device)
            x2 = batch[second_key].to(device)
            logits, _ = model(x1, x2)
            y_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            y_trues.append(batch["label"].numpy())
            ids.extend(batch["id"])

        y_true = np.concatenate(y_trues, axis=0)
        y_prob = np.concatenate(y_probs, axis=0)
        metrics = compute_classification_metrics(y_true, y_prob, class_names=class_names, include_kappa=include_kappa)
        fold_results.append(metrics)

        y_pred = np.argmax(y_prob, axis=1)
        for sid, yt, yp in zip(ids, y_true, y_pred):
            all_preds_rows.append({"fold": fold_idx, "id": sid, "y_true": int(yt), "y_pred": int(yp)})
        print(f"[EVAL {args.dataset.upper()} Fold {fold_idx}] ACC={metrics['ACC']:.4f} BA={metrics['BA']:.4f} Macro-F1={metrics['Macro_F1']:.4f} MCC={metrics['MCC']:.4f} mAUC={metrics['mAUC']:.4f}")

    metric_keys = ["ACC", "BA", "Macro_F1", "MCC", "mAUC"] + (["Kappa", "QWK"] if include_kappa else [])
    agg = {}
    print("\n" + "=" * 64)
    print(f"AMVNet Evaluation Summary ({args.dataset.upper()} | {len(fold_results)} folds)")
    print("=" * 64)
    for k in metric_keys:
        vals = [m[k] for m in fold_results if not np.isnan(m[k])]
        agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        print(f"  {k:10s}: {agg[k]['mean']:.4f} ± {agg[k]['std']:.4f}")

    with open(os.path.join(out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "aggregate": agg, "folds": fold_results}, f, indent=2)
    pd.DataFrame(all_preds_rows).to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    print(f"Saved evaluation report to {out_dir}")


if __name__ == "__main__":
    main()
