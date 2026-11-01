"""
5-fold pipeline: JEPA pretraining -> context-encoder embedding extraction
+ CSV tabular features (concatenated) -> XGBoost classifier ->
mean +/- SD metrics across folds.

CHANGES FROM THE ORIGINAL (search "CSV FUSION" to find every touch point):
  - Loads Features_Regional_and_global.csv once at startup into a
    {step_id: np.array(20,)} dict, keyed by event folder name.
  - extract_embeddings() now also looks up and returns each event's
    tabular row, in the same row order as the embeddings.
  - run_fold() z-scores the tabular block using TRAIN-fold stats only
    (StandardScaler fit on train, applied to test - never fit on test),
    then concatenates [embedding | scaled tabular] into one feature
    vector per event, BEFORE patient-level aggregation. Aggregation
    (mean-pooling per patient) doesn't care what's in the columns, so
    it works unchanged on the wider concatenated vectors.

Label scheme (from the dataset naming convention):
  GC, GD  -> no neuropathy -> label 0
  NL, NS  -> neuropathy    -> label 1
Label is read from the first "_"-separated token of the event folder name
(e.g. "GD_39_Marche1_event_004" -> "GD" -> 0). Unchanged from original -
still NOT read from the CSV's "group" column, to keep one source of truth
for labels.

This assumes train_jepa.py is in the same folder and reuses its JEPA model,
GaitDataset, and masking code rather than redefining them.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from train_jepa import JEPA, GaitDataset, sample_mask, ema_momentum

LABEL_MAP = {"GC": 0, "GD": 0, "NL": 1, "NS": 1}

STRATEGY_WEIGHTS = {
    "random": (1.0, 0.0, 0.0),
    "anatomy": (0.0, 1.0, 0.0),
    "mixed": (0.0, 0.0, 1.0),
}


def label_from_name(event_name: str) -> int:
    prefix = event_name.split("_")[0]
    if prefix not in LABEL_MAP:
        raise ValueError(f"Unrecognized group prefix '{prefix}' in event name '{event_name}'")
    return LABEL_MAP[prefix]


def patient_id_from_name(event_name: str) -> str:
    parts = event_name.split("_")
    if len(parts) < 2:
        raise ValueError(f"Can't parse patient id from event name '{event_name}'")
    return "_".join(parts[:2])


# ---- CSV FUSION: load tabular features once ----
def load_tabular_features(csv_path: str):
    df = pd.read_csv(csv_path)
    id_cols = {"patient_id", "group", "step_id"}
    feature_cols = [c for c in df.columns if c not in id_cols]
    step_ids = df["step_id"].to_numpy()
    feature_matrix = df[feature_cols].to_numpy(dtype=np.float32)
    tab_dict = {sid: feature_matrix[i] for i, sid in enumerate(step_ids)}
    print(f"Loaded {len(tab_dict)} CSV rows, {len(feature_cols)} tabular features: {feature_cols}")
    return tab_dict, feature_cols
# ------------------------


def train_jepa_on_fold(train_dir: Path, args, device, strategy_weights):
    ds = GaitDataset(train_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                         num_workers=args.num_workers, drop_last=True)

    model = JEPA(
        embed_dim=args.embed_dim, enc_depth=args.enc_depth,
        pred_depth=args.pred_depth, num_heads=args.num_heads,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(loader)
    step = 0

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for x, _names in loader:
            x = x.to(device)
            (context_indices, target_indices), _strategy = sample_mask(strategy_weights)
            pred, target = model(x, context_indices, target_indices)
            loss = F.smooth_l1_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            momentum = ema_momentum(step, total_steps, args.ema_start, args.ema_end)
            model.update_target_encoder(momentum)
            epoch_loss += loss.item()
            step += 1

        if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
            print(f"    epoch {epoch + 1}/{args.epochs} - loss: {epoch_loss / len(loader):.5f}")

    return model


@torch.no_grad()
def extract_embeddings(model: JEPA, split_dir: Path, device, tabular_dict, batch_size=32, num_workers=2):
    """CSV FUSION: now also returns X_tab (N, n_tabular_features), aligned
    row-for-row with the returned embeddings, plus the raw event names."""
    ds = GaitDataset(split_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()

    all_embeds, all_labels, all_patient_ids, all_tab, all_names = [], [], [], [], []
    for x, names in loader:
        x = x.to(device)
        tokens = model.context_encoder(x)          # (B, 65, embed_dim), no masking
        pooled = tokens.mean(dim=1)                 # (B, embed_dim)
        all_embeds.append(pooled.cpu().numpy())
        for n in names:
            all_labels.append(label_from_name(n))
            all_patient_ids.append(patient_id_from_name(n))
            all_names.append(n)
            if n not in tabular_dict:
                raise KeyError(
                    f"Event '{n}' has no matching CSV row (step_id lookup failed). "
                    f"Check that step_id strings in the CSV exactly match event folder names."
                )
            all_tab.append(tabular_dict[n])

    return (np.concatenate(all_embeds, axis=0), np.array(all_labels),
            np.array(all_patient_ids), np.stack(all_tab, axis=0), np.array(all_names))


def aggregate_to_patient_level(embeds, labels, patient_ids):
    unique_patients = sorted(set(patient_ids.tolist()))
    patient_embeds, patient_labels = [], []
    for pid in unique_patients:
        mask = patient_ids == pid
        pid_labels = set(labels[mask].tolist())
        assert len(pid_labels) == 1, (
            f"Patient {pid} has inconsistent labels across events: {pid_labels}"
        )
        patient_embeds.append(embeds[mask].mean(axis=0))
        patient_labels.append(labels[mask][0])
    return (np.stack(patient_embeds, axis=0), np.array(patient_labels),
            np.array(unique_patients))


def run_fold(fold: int, args, device, strategy_weights, strategy_label: str, tabular_dict):
    fold_dir = Path(args.data_root) / f"fold_{fold}"
    train_dir, test_dir = fold_dir / "train", fold_dir / "test"

    print(f"[{strategy_label}][fold {fold}] training JEPA ({args.epochs} epochs)...")
    model = train_jepa_on_fold(train_dir, args, device, strategy_weights)

    if args.save_checkpoints:
        ckpt_dir = Path(args.output_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "args": vars(args)},
                   ckpt_dir / f"jepa_{strategy_label}_fold{fold}_final.pt")

    print(f"[{strategy_label}][fold {fold}] extracting embeddings + tabular features...")
    X_train_emb, y_train, pid_train, X_train_tab, _ = extract_embeddings(
        model, train_dir, device, tabular_dict, args.batch_size, args.num_workers)
    X_test_emb, y_test, pid_test, X_test_tab, _ = extract_embeddings(
        model, test_dir, device, tabular_dict, args.batch_size, args.num_workers)

    # ---- CSV FUSION: z-score tabular block on TRAIN stats only, then concatenate ----
    scaler = StandardScaler()
    X_train_tab = scaler.fit_transform(X_train_tab)
    X_test_tab = scaler.transform(X_test_tab)

    X_train = np.concatenate([X_train_emb, X_train_tab], axis=1)
    X_test = np.concatenate([X_test_emb, X_test_tab], axis=1)
    print(f"[{strategy_label}][fold {fold}] fused feature width: "
          f"{X_train_emb.shape[1]} (embedding) + {X_train_tab.shape[1]} (tabular) = {X_train.shape[1]}")
    # ------------------------

    print(f"[{strategy_label}][fold {fold}] event-level train label counts: "
          f"{dict(zip(*np.unique(y_train, return_counts=True)))} | "
          f"test label counts: {dict(zip(*np.unique(y_test, return_counts=True)))}")

    if args.agg_level == "patient":
        X_train, y_train, pid_train = aggregate_to_patient_level(X_train, y_train, pid_train)
        X_test, y_test, pid_test = aggregate_to_patient_level(X_test, y_test, pid_test)
        print(f"[{strategy_label}][fold {fold}] patient-level: "
              f"{len(pid_train)} train patients {dict(zip(*np.unique(y_train, return_counts=True)))} | "
              f"{len(pid_test)} test patients {dict(zip(*np.unique(y_test, return_counts=True)))}")
        if len(set(y_test.tolist())) < 2:
            print(f"[{strategy_label}][fold {fold}] WARNING: test set has only one class at "
                  f"patient level - AUC is undefined for this fold, will record NaN.")

    print(f"[{strategy_label}][fold {fold}] training classifier...")
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    try:
        auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        auc = float("nan")

    metrics = {
        "auc": auc,
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "sensitivity": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "specificity": recall_score(y_test, y_pred, pos_label=0, zero_division=0),
        "brier": brier_score_loss(y_test, y_prob),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print(f"[{strategy_label}][fold {fold}] confusion matrix "
          f"(rows=true, cols=pred, order=[0=no-neuropathy,1=neuropathy]):\n{cm}")
    print(f"[{strategy_label}][fold {fold}] metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics, cm


def run_strategy(strategy_label: str, strategy_weights, args, device, tabular_dict):
    all_metrics = []
    all_cms = []
    for fold in range(args.num_folds):
        metrics, cm = run_fold(fold, args, device, strategy_weights, strategy_label, tabular_dict)
        all_metrics.append(metrics)
        all_cms.append(cm)

    summary = {}
    keys = all_metrics[0].keys()
    print(f"\n=== {strategy_label.upper()} summary across folds (mean +/- SD) ===")
    for k in keys:
        vals = np.array([m[k] for m in all_metrics])
        n_nan = np.isnan(vals).sum()
        mean, std = np.nanmean(vals), np.nanstd(vals)
        summary[k] = (mean, std)
        suffix = f" (from {len(vals) - n_nan}/{len(vals)} folds, {n_nan} undefined)" if n_nan else ""
        print(f"{k.upper()} = {mean:.3f} +/- {std:.3f}{suffix}")

    total_cm = np.sum(all_cms, axis=0)
    print(f"\n=== {strategy_label.upper()} aggregate confusion matrix (summed across {args.num_folds} folds) ===")
    print(f"                pred=0(no-neuropathy)   pred=1(neuropathy)")
    print(f"true=0          {total_cm[0, 0]:>18}   {total_cm[0, 1]:>15}")
    print(f"true=1          {total_cm[1, 0]:>18}   {total_cm[1, 1]:>15}")

    return summary, total_cm


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tabular_dict, _feature_cols = load_tabular_features(args.csv_path)

    if args.strategy == "all":
        results = {}
        cms = {}
        for label in ["random", "anatomy", "mixed"]:
            print(f"\n{'#' * 60}\n# RUNNING STRATEGY: {label}\n{'#' * 60}")
            results[label], cms[label] = run_strategy(label, STRATEGY_WEIGHTS[label], args, device, tabular_dict)

        print(f"\n{'=' * 60}\n=== STRATEGY COMPARISON (mean +/- SD across 5 folds) ===\n"
              f"    (higher is better for all metrics EXCEPT brier, where lower is better)\n{'=' * 60}")
        header = f"{'metric':<12}" + "".join(f"{label:>20}" for label in results)
        print(header)
        for k in results["random"].keys():
            row = f"{k.upper():<12}"
            for label in results:
                mean, std = results[label][k]
                row += f"{mean:>13.3f} +/-{std:<5.3f}"
            print(row)

        best_label = max(results, key=lambda label: results[label]["auc"][0])
        print(f"\nBest strategy by mean AUC: {best_label} "
              f"(AUC = {results[best_label]['auc'][0]:.3f} +/- {results[best_label]['auc'][1]:.3f})")

    elif args.strategy in STRATEGY_WEIGHTS:
        run_strategy(args.strategy, STRATEGY_WEIGHTS[args.strategy], args, device, tabular_dict)

    else:
        strategy_weights = (args.random_weight, args.anatomy_weight, args.mixed_weight)
        run_strategy("mixed-per-batch", strategy_weights, args, device, tabular_dict)


def build_argparser():
    p = argparse.ArgumentParser(description="5-fold JEPA pretrain + linear-probe evaluation, fused with CSV tabular features")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--csv_path", type=str, required=True,
                    help="Path to Features_Regional_and_global.csv")
    p.add_argument("--num_folds", type=int, default=5)
    p.add_argument("--output_dir", type=str, default="./jepa_checkpoints")
    p.add_argument("--save_checkpoints", action="store_true")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--embed_dim", type=int, default=128) # was 128 in train_jepa.py, but smaller is faster and seems to work fine
    p.add_argument("--enc_depth", type=int, default=6)
    p.add_argument("--pred_depth", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--ema_start", type=float, default=0.996)
    p.add_argument("--ema_end", type=float, default=1.0)
    p.add_argument("--strategy", type=str, default=None,
                    choices=["random", "anatomy", "mixed", "all"])
    p.add_argument("--random_weight", type=float, default=1.0)
    p.add_argument("--anatomy_weight", type=float, default=1.0)
    p.add_argument("--mixed_weight", type=float, default=1.0)
    p.add_argument("--agg_level", type=str, default="patient", choices=["event", "patient"])
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    main(args)