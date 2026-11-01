"""
JEPA (Joint-Embedding Predictive Architecture) pretraining on the plantar
pressure gait dataset (NPY_maps_normalized).

Data assumptions (from the preprocessing pipeline):
  - Each sample is a (4, 39, 20) float32 tensor: [P_contact, P_mean, P_peak, P_PTI],
    already cropped/resized/straightened and z-score normalized (P_contact excluded).
  - Data on disk is laid out as:
      <data_root>/fold_<i>/{train,test}/<event_folder_name>/P_contact.npy
                                                            /P_mean.npy
                                                            /P_peak.npy
                                                            /P_PTI.npy
      <data_root>/fold_<i>/stats.json   (train-derived mean/std, not needed here
                                          since arrays are already normalized)

Patch grid: patch size (3 rows, 4 cols) over a 39x20 map -> 13x5 = 65 patches.
Anatomy regions (approximate, since regions don't align exactly to 3-row patches):
  forefoot  -> orig rows 0-5   -> patch rows 0-1  (~46% of length)
  midfoot   -> orig rows 6-8   -> patch row  2    (~23%)
  rearfoot  -> orig rows 9-38  -> patch rows 3-12 (~31% intended, but rearfoot
               is actually rows 9-38 here since forefoot/midfoot only cover the
               first 9 of 39 rows -- see note in get_anatomy_mask_indices()).

IMPORTANT SIMPLIFICATION: masks are sampled once per BATCH, not per sample.
This is not strict I-JEPA (which masks per-sample) but keeps the encoder
forward pass a single vectorized batched matmul instead of a slow per-sample
loop. If you need per-sample masking later, swap the mask sampling into the
Dataset's __getitem__ or collate_fn and gather per-sample in the encoder.

This is self-supervised: no labels are used, so the 2.8:1 class imbalance
you found earlier doesn't matter for this script. It only matters once you
fine-tune a classification head on top of the pretrained encoder later.
"""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

ARRAY_NAMES = ["P_contact", "P_mean", "P_peak", "P_PTI"]


class GaitDataset(Dataset):
    """Loads (4, 39, 20) float32 tensors from an event folder tree."""

    def __init__(self, split_dir: Path):
        self.split_dir = Path(split_dir)
        self.event_dirs = sorted(
            [p for p in self.split_dir.iterdir() if p.is_dir()]
        )
        if len(self.event_dirs) == 0:
            raise RuntimeError(f"No event folders found under {split_dir}")

    def __len__(self):
        return len(self.event_dirs)

    def __getitem__(self, idx):
        event_dir = self.event_dirs[idx]
        arrays = [
            np.load(event_dir / f"{name}.npy").astype(np.float32)
            for name in ARRAY_NAMES
        ]
        x = np.stack(arrays, axis=0)  # (4, 39, 20)
        return torch.from_numpy(x), event_dir.name


# --------------------------------------------------------------------------
# Patch grid / masking utilities
# --------------------------------------------------------------------------

H, W = 39, 20
PATCH_H, PATCH_W = 3, 4
GRID_H, GRID_W = H // PATCH_H, W // PATCH_W  # 13, 5
NUM_PATCHES = GRID_H * GRID_W  # 65

# patch-row index -> which anatomy region it belongs to (approximate mapping,
# see module docstring)
FOREFOOT_PATCH_ROWS = list(range(0, 6))    # 6/13 = 46%
MIDFOOT_PATCH_ROWS  = [6, 7, 8]            # 3/13 = 23%
REARFOOT_PATCH_ROWS = list(range(9, 13))   # 4/13 = 31%
REGION_PATCH_ROWS = {
    "forefoot": FOREFOOT_PATCH_ROWS,
    "midfoot": MIDFOOT_PATCH_ROWS,
    "rearfoot": REARFOOT_PATCH_ROWS,
}


def _rows_to_patch_indices(rows):
    idx = []
    for r in rows:
        for c in range(GRID_W):
            idx.append(r * GRID_W + c)
    return idx


def get_anatomy_mask_indices(region: str = None):
    """Target = one anatomical region (all patches in those rows).
    Context = every other patch."""
    if region is None:
        region = random.choice(list(REGION_PATCH_ROWS.keys()))
    target = _rows_to_patch_indices(REGION_PATCH_ROWS[region])
    context = [i for i in range(NUM_PATCHES) if i not in target]
    return context, target


def get_random_mask_indices(mask_ratio: float = 0.5): # change to 0.5
    """Target = a random subset of patches. Context = the rest."""
    n_target = max(1, int(NUM_PATCHES * mask_ratio))
    perm = list(range(NUM_PATCHES))
    random.shuffle(perm)
    target = sorted(perm[:n_target])
    context = sorted(perm[n_target:])
    return context, target


def get_mixed_mask_indices(random_ratio: float = 0.2):
    """Target = one anatomical region PLUS some random extra patches
    elsewhere. Context = the rest."""
    region = random.choice(list(REGION_PATCH_ROWS.keys()))
    anatomy_target = set(_rows_to_patch_indices(REGION_PATCH_ROWS[region]))
    remaining = [i for i in range(NUM_PATCHES) if i not in anatomy_target]
    n_extra = max(1, int(len(remaining) * random_ratio))
    random.shuffle(remaining)
    extra_target = set(remaining[:n_extra])
    target = sorted(anatomy_target | extra_target)
    context = [i for i in range(NUM_PATCHES) if i not in target]
    return context, target


def sample_mask(strategy_weights=(1, 1, 1)):
    """strategy_weights = (random, anatomy, mixed) relative sampling weights."""
    strategy = random.choices(
        ["random", "anatomy", "mixed"], weights=strategy_weights, k=1
    )[0]
    if strategy == "random":
        return get_random_mask_indices(), strategy
    elif strategy == "anatomy":
        return get_anatomy_mask_indices(), strategy
    else:
        return get_mixed_mask_indices(), strategy


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    def __init__(self, in_channels=4, embed_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=(PATCH_H, PATCH_W),
            stride=(PATCH_H, PATCH_W),
        )

    def forward(self, x):
        # x: (B, 4, 39, 20) -> (B, embed_dim, 13, 5) -> (B, 65, embed_dim)
        x = self.proj(x)
        B, C, gh, gw = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, 65, C)
        return x


class Encoder(nn.Module):
    """Shared architecture used for both context and target encoders."""

    def __init__(self, embed_dim=128, depth=6, num_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, NUM_PATCHES, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, keep_indices=None):
        """x: (B, 4, 39, 20). If keep_indices is given, only embed/encode
        those patch positions (used for the context encoder)."""
        tokens = self.patch_embed(x) + self.pos_embed  # (B, 65, D)
        if keep_indices is not None:
            tokens = tokens[:, keep_indices, :]
        tokens = self.blocks(tokens)
        return self.norm(tokens)


class Predictor(nn.Module):
    """Takes context tokens + mask tokens (at target positions) and predicts
    the target encoder's representation at those positions."""

    def __init__(self, embed_dim=128, pred_dim=64, depth=4, num_heads=4,
                 mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.embed_to_pred = nn.Linear(embed_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, NUM_PATCHES, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=num_heads,
            dim_feedforward=int(pred_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(pred_dim)
        self.pred_to_embed = nn.Linear(pred_dim, embed_dim)

    def forward(self, context_tokens, context_indices, target_indices):
        B = context_tokens.shape[0]
        ctx = self.embed_to_pred(context_tokens) + self.pos_embed[:, context_indices, :]
        mask_tokens = self.mask_token.expand(B, len(target_indices), -1)
        mask_tokens = mask_tokens + self.pos_embed[:, target_indices, :]
        seq = torch.cat([ctx, mask_tokens], dim=1)
        seq = self.blocks(seq)
        seq = self.norm(seq)
        pred_target = seq[:, ctx.shape[1]:, :]  # only the mask-token outputs
        return self.pred_to_embed(pred_target)


class JEPA(nn.Module):
    def __init__(self, embed_dim=128, enc_depth=6, pred_depth=4, num_heads=4):
        super().__init__()
        self.context_encoder = Encoder(embed_dim=embed_dim, depth=enc_depth, num_heads=num_heads)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = Predictor(embed_dim=embed_dim, depth=pred_depth, num_heads=num_heads)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float):
        for tp, cp in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            tp.data.mul_(momentum).add_(cp.data, alpha=1 - momentum)

    def forward(self, x, context_indices, target_indices):
        context_tokens = self.context_encoder(x, keep_indices=context_indices)
        with torch.no_grad():
            full_target_tokens = self.target_encoder(x)  # (B, 65, D)
            target_tokens = full_target_tokens[:, target_indices, :]
        pred_tokens = self.predictor(context_tokens, context_indices, target_indices)
        return pred_tokens, target_tokens.detach()


# --------------------------------------------------------------------------
# EMA momentum schedule
# --------------------------------------------------------------------------

def ema_momentum(step, total_steps, start=0.996, end=1.0):
    return end - (end - start) * (np.cos(np.pi * step / total_steps) + 1) / 2


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = Path(args.data_root)
    fold_dir = data_root / f"fold_{args.fold}"
    train_dir = fold_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"{train_dir} not found")

    train_ds = GaitDataset(train_dir)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )
    print(f"Fold {args.fold}: {len(train_ds)} training events")

    model = JEPA(
        embed_dim=args.embed_dim,
        enc_depth=args.enc_depth,
        pred_depth=args.pred_depth,
        num_heads=args.num_heads,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    step = 0

    ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    strategy_weights = (args.random_weight, args.anatomy_weight, args.mixed_weight)
    strategy_counts = {"random": 0, "anatomy": 0, "mixed": 0}

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        for x, _names in train_loader:
            x = x.to(device)

            (context_indices, target_indices), strategy = sample_mask(strategy_weights)
            strategy_counts[strategy] += 1

            pred, target = model(x, context_indices, target_indices)
            loss = F.smooth_l1_loss(pred, target) # the Loss function

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            momentum = ema_momentum(step, total_steps, args.ema_start, args.ema_end)
            model.update_target_encoder(momentum)

            epoch_loss += loss.item()
            step += 1

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.5f} - "
              f"mask strategy counts so far: {strategy_counts}")

        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_path = ckpt_dir / f"jepa_fold{args.fold}_epoch{epoch + 1}.pt"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    print("Training complete.")


def build_argparser():
    p = argparse.ArgumentParser(description="JEPA pretraining on the gait pressure dataset")
    p.add_argument("--data_root", type=str, required=True,
                    help="Path to NPY_maps_normalized (contains fold_<i> subfolders)")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--output_dir", type=str, default="./jepa_checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--enc_depth", type=int, default=6)
    p.add_argument("--pred_depth", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--ema_start", type=float, default=0.996)
    p.add_argument("--ema_end", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=10)
    # relative sampling weights for the three masking strategies
    p.add_argument("--random_weight", type=float, default=1.0)
    p.add_argument("--anatomy_weight", type=float, default=1.0)
    p.add_argument("--mixed_weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)