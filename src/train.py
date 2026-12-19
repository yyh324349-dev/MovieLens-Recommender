# %% ------------------------------------------------------------------------
"""Training loops: point-wise BCE for the MLP, next-item BCE with sampled
negatives for the sequence models, with per-epoch validation-AUC selection."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (BATCH_SIZE, LR, MAX_SEQ_LEN, NEG_PER_POS_MLP, NEG_PER_POS_SEQ,
                    NUM_EPOCHS_MLP, NUM_EPOCHS_SEQ, SEED, WEIGHT_DECAY)
from data_utils import MLPPairDataset, SeqDataset, collate_seq, sample_negatives
from evaluate import evaluate_auc


# %% ------------------------------------------------------------------------
def set_seed(seed=SEED):
    """Make runs reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# %% ------------------------------------------------------------------------
def train_mlp(model, data, device="cpu", epochs=NUM_EPOCHS_MLP, lr=LR,
              extra_pairs=None, clip=5.0, log=print):
    """Point-wise training on (user, item) pairs with sampled negatives.

    Each sample carries a weight.  Real positives and all negatives use
    weight 1; a synthetic positive `(u, i, rating)` from the GAN is weighted
    by rating / mean_train_rating, so generated rating values influence the
    loss directly.
    """
    ds = MLPPairDataset(data, NEG_PER_POS_MLP, extra_pairs=extra_pairs)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    model.to(device)
    losses = []
    for ep in range(1, epochs + 1):
        t0, running = time.time(), 0.0
        for u, i, y, w in loader:
            u, i, y, w = (u.to(device), i.to(device), y.float().to(device),
                          w.float().to(device))
            per_sample = F.binary_cross_entropy_with_logits(
                model(u, i), y, reduction="none")
            loss = (per_sample * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item() * len(u)
        losses.append(running / len(ds))
        log(f"  epoch {ep:02d} | bce {losses[-1]:.4f} | {time.time() - t0:.1f}s")
    return losses


# %% ------------------------------------------------------------------------
def train_seq(model, data, device="cpu", epochs=NUM_EPOCHS_SEQ, lr=LR,
              neg_per_pos=NEG_PER_POS_SEQ, clip=5.0, log=print):
    """Next-item training. For every history position the model predicts the
    actual next item (label 1) against sampled unseen negatives (label 0);
    the epoch checkpoint with the best validation AUC is kept.

    `clip` (grad-norm clip) matters for the tied-output Transformer, whose
    unbounded user vector can otherwise runaway against the item embeddings.
    """
    ds = SeqDataset(data, MAX_SEQ_LEN)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate_seq)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    crit = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    model.to(device)
    history = {"loss": [], "val_auc": []}
    best_auc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        t0, running, seen = time.time(), 0.0, 0
        model.train()
        for seq, lengths, targets, users in loader:
            seq, lengths, targets = (seq.to(device), lengths.to(device),
                                     targets.to(device))
            h = model.encode(seq, lengths)                     # [B, D]
            pos_scores = model.score_items(h, targets)         # [B]
            negs = sample_negatives(data, users.numpy(), neg_per_pos, rng)
            neg_items = torch.as_tensor(negs, dtype=torch.int64, device=device)
            neg_scores = model.score_items(h, neg_items)       # [B, n]
            logits = torch.cat([pos_scores, neg_scores.flatten()])
            labels = torch.cat([torch.ones_like(pos_scores),
                                torch.zeros_like(neg_scores).flatten()])
            loss = crit(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            bs = len(targets)
            running += loss.item() * bs
            seen += bs
        history["loss"].append(running / seen)
        val_auc = evaluate_auc(model, data, device=device, split="val")
        history["val_auc"].append(val_auc)
        flag = ""
        if val_auc > best_auc:
            best_auc, best_state = val_auc, copy.deepcopy(model.state_dict())
            flag = "  *best"
        log(f"  epoch {ep:02d} | bce {history['loss'][-1]:.4f} "
            f"| val AUC {val_auc:.4f} | {time.time() - t0:.1f}s{flag}")
    model.load_state_dict(best_state)
    log(f"  -> restored best checkpoint (val AUC {best_auc:.4f})")
    return history
