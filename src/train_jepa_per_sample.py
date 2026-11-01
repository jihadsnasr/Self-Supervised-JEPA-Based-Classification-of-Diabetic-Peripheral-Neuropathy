"""
JEPA pretraining on the plantar pressure gait dataset - PER-SAMPLE MASKING.

Changed from the original per-batch version: every sample in a batch now
gets its own independently-sampled context/target mask, instead of one
mask being shared by the whole batch. Search "PER-SAMPLE" to find every
touch point vs. the original.

Why: sharing one mask across a batch throws away training signal diversity
you get for free otherwise (32 samples in a batch = 32 different masks
instead of 1). Cheap on this dataset size (39x20 maps, 65 patches) - no
real compute cost to doing it per-sample here.

Mechanics: anatomy/mixed masks produce a different number of target
patches depending on which region got picked, so a batch of per-sample
masks has variable-length context/target sets. We pad each sample's index
list to the batch's max length and use a padding mask so the transformer
(and the loss) ignore the padding - this is the standard way to batch
variable-length sequences, not a hack specific to this script.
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
# Patch grid / masking utilities (unchanged from original)
# --------------------------------------------------------------------------

H, W = 39, 20
PATCH_H, PATCH_W = 3, 4
GRID_H, GRID_W = H // PATCH_H, W // PATCH_W  # 13, 5
NUM_PATCHES = GRID_H * GRID_W  # 65

FOREFOOT_PATCH_ROWS = [0, 1]
MIDFOOT_PATCH_ROWS = [2]
REARFOOT_PATCH_ROWS = list(range(3, GRID_H))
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
    if region is None:
        region = random.choice(list(REGION_PATCH_ROWS.keys()))
    target = _rows_to_patch_indices(REGION_PATCH_ROWS[region])
    context = [i for i in range(NUM_PATCHES) if i not in target]
    return context, target


def get_random_mask_indices(mask_ratio: float = 0.5):
    n_target = max(1, int(NUM_PATCHES * mask_ratio))
    perm = list(range(NUM_PATCHES))
    random.shuffle(perm)
    target = sorted(perm[:n_target])
    context = sorted(perm[n_target:])
    return context, target


def get_mixed_mask_indices(random_ratio: float = 0.2):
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
# Dataset - PER-SAMPLE: mask is sampled here, per event, not in the train loop
# --------------------------------------------------------------------------

ARRAY_NAMES = ["P_contact", "P_mean", "P_peak", "P_PTI"]


class GaitDataset(Dataset):
    def __init__(self, split_dir: Path, strategy_weights=(1, 1, 1)):
        self.split_dir = Path(split_dir)
        self.strategy_weights = strategy_weights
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
        # PER-SAMPLE: each event draws its own mask right here
        (context_indices, target_indices), _strategy = sample_mask(self.strategy_weights)
        return torch.from_numpy(x), context_indices, target_indices


def collate_masked_batch(batch):
    """PER-SAMPLE: pads each sample's context/target index list to the
    batch's max length and returns padding masks so the model and loss
    can ignore the pad slots. True in a padding mask = "ignore this slot"."""
    xs, ctx_list, tgt_list = zip(*batch)
    x = torch.stack(xs, dim=0)  # (B, 4, 39, 20)

    B = len(batch)
    max_ctx = max(len(c) for c in ctx_list)
    max_tgt = max(len(t) for t in tgt_list)

    ctx_idx = torch.zeros(B, max_ctx, dtype=torch.long)
    tgt_idx = torch.zeros(B, max_tgt, dtype=torch.long)
    ctx_pad_mask = torch.ones(B, max_ctx, dtype=torch.bool)     # True = PAD
    tgt_valid_mask = torch.zeros(B, max_tgt, dtype=torch.bool)  # True = real (not pad)

    for i, (c, t) in enumerate(zip(ctx_list, tgt_list)):
        ctx_idx[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        ctx_pad_mask[i, :len(c)] = False
        tgt_idx[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        tgt_valid_mask[i, :len(t)] = True

    return x, ctx_idx, ctx_pad_mask, tgt_idx, tgt_valid_mask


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
        x = self.proj(x)
        B, C, gh, gw = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, 65, C)
        return x


class Encoder(nn.Module):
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

    def forward(self, x, keep_indices=None, key_padding_mask=None):
        """x: (B, 4, 39, 20).
        PER-SAMPLE: keep_indices is now (B, K) - a different set of patch
        indices per sample - instead of a flat list shared by the batch.
        key_padding_mask: (B, K) bool, True at padded slots (ignored by
        the transformer's attention)."""
        tokens = self.patch_embed(x) + self.pos_embed  # (B, 65, D)
        if keep_indices is not None:
            D = tokens.shape[-1]
            idx = keep_indices.unsqueeze(-1).expand(-1, -1, D)  # (B, K, D)
            tokens = torch.gather(tokens, 1, idx)
        tokens = self.blocks(tokens, src_key_padding_mask=key_padding_mask)
        return self.norm(tokens)


class Predictor(nn.Module):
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

    def forward(self, context_tokens, context_indices, target_indices,
                ctx_pad_mask, tgt_valid_mask):
        """PER-SAMPLE: context_indices/target_indices are now (B, K) index
        tensors (padded), so positional embeddings are gathered per-sample
        instead of sliced once for the whole batch."""
        B, Kc, _ = context_tokens.shape
        Kt = target_indices.shape[1]
        D = self.pos_embed.shape[-1]

        ctx_pos = torch.gather(
            self.pos_embed.expand(B, -1, -1), 1,
            context_indices.unsqueeze(-1).expand(-1, -1, D),
        )
        ctx = self.embed_to_pred(context_tokens) + ctx_pos

        tgt_pos = torch.gather(
            self.pos_embed.expand(B, -1, -1), 1,
            target_indices.unsqueeze(-1).expand(-1, -1, D),
        )
        mask_tokens = self.mask_token.expand(B, Kt, -1) + tgt_pos

        seq = torch.cat([ctx, mask_tokens], dim=1)
        tgt_pad_mask = ~tgt_valid_mask  # True = pad
        full_pad_mask = torch.cat([ctx_pad_mask, tgt_pad_mask], dim=1)

        seq = self.blocks(seq, src_key_padding_mask=full_pad_mask)
        seq = self.norm(seq)
        pred_target = seq[:, Kc:, :]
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

    def forward(self, x, context_indices, ctx_pad_mask, target_indices, tgt_valid_mask):
        context_tokens = self.context_encoder(
            x, keep_indices=context_indices, key_padding_mask=ctx_pad_mask
        )
        with torch.no_grad():
            full_target_tokens = self.target_encoder(x)  # (B, 65, D), no masking
            D = full_target_tokens.shape[-1]
            idx = target_indices.unsqueeze(-1).expand(-1, -1, D)
            target_tokens = torch.gather(full_target_tokens, 1, idx)

        pred_tokens = self.predictor(
            context_tokens, context_indices, target_indices, ctx_pad_mask, tgt_valid_mask
        )
        return pred_tokens, target_tokens.detach()


def masked_smooth_l1(pred, target, valid_mask):
    """PER-SAMPLE: padded target slots must not count toward the loss -
    plain F.smooth_l1_loss(pred, target) would silently average them in."""
    loss = F.smooth_l1_loss(pred, target, reduction="none")  # (B, Kt, D)
    loss = loss.mean(dim=-1)                                  # (B, Kt)
    loss = loss * valid_mask.float()
    return loss.sum() / valid_mask.float().sum().clamp_min(1.0)


# --------------------------------------------------------------------------
# EMA momentum schedule (unchanged)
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

    strategy_weights = (args.random_weight, args.anatomy_weight, args.mixed_weight)

    # PER-SAMPLE: dataset now owns mask sampling, and we pass our collate_fn
    train_ds = GaitDataset(train_dir, strategy_weights=strategy_weights)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
        collate_fn=collate_masked_batch,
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

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        # PER-SAMPLE: masks come out of the loader now, one set per sample -
        # no sample_mask() call left in the train loop.
        for x, ctx_idx, ctx_pad_mask, tgt_idx, tgt_valid_mask in train_loader:
            x = x.to(device)
            ctx_idx = ctx_idx.to(device)
            ctx_pad_mask = ctx_pad_mask.to(device)
            tgt_idx = tgt_idx.to(device)
            tgt_valid_mask = tgt_valid_mask.to(device)

            pred, target = model(x, ctx_idx, ctx_pad_mask, tgt_idx, tgt_valid_mask)
            loss = masked_smooth_l1(pred, target, tgt_valid_mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            momentum = ema_momentum(step, total_steps, args.ema_start, args.ema_end)
            model.update_target_encoder(momentum)

            epoch_loss += loss.item()
            step += 1

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.5f}")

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
    p = argparse.ArgumentParser(description="JEPA pretraining on the gait pressure dataset (per-sample masking)")
    p.add_argument("--data_root", type=str, required=True)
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