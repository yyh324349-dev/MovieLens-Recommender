# %% ------------------------------------------------------------------------
"""Ranking-based evaluation over the FULL candidate set (all never-interacted
items): per-user AUC, MAP@10, NDCG@10, Hit@10, plus top-10 recommendation."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import AT_K, MAX_SEQ_LEN


# %% ------------------------------------------------------------------------
def encode_all_users(model, data, device):
    """One batched forward pass per user -> user representation matrix [U, D]."""
    model.eval()
    seqs = [s[-MAX_SEQ_LEN:] for s in data.train_seqs]
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.int64)
    seq = torch.nn.utils.rnn.pad_sequence(
        [torch.as_tensor(s, dtype=torch.int64) for s in seqs], batch_first=True)
    with torch.no_grad():
        return model.encode(seq.to(device), lengths.to(device))


# %% ------------------------------------------------------------------------
def _score_candidates(model, data, u, cand, device, H):
    """Scores of one user's candidates. Sequence models reuse the cached user
    vector H[u]; the point-wise MLP scores every (user, item) pair in chunks."""
    items = torch.as_tensor(cand, dtype=torch.int64, device=device)
    if H is not None:
        return model.score_items(H[u:u + 1], items).reshape(-1).cpu().numpy()
    users = torch.full((len(cand),), u, dtype=torch.int64, device=device)
    out = []
    for s in range(0, len(cand), 1 << 20):
        out.append(model.score_pairs(users[s:s + (1 << 20)],
                                     items[s:s + (1 << 20)]).cpu().numpy())
    return np.concatenate(out)


# %% ------------------------------------------------------------------------
def _candidates(data, u, split):
    """Candidate list = held-out positives + all never-interacted items,
    together with the 0/1 relevance vector used for AUC."""
    pos = data.val_pos[u] if split == "val" else data.test_pos[u]
    pool = data.unseen[u]
    cand = np.concatenate([pos, pool]).astype(np.int64)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(pool))])
    return cand, y, set(pos.tolist())


# %% ------------------------------------------------------------------------
def average_precision_at_k(ranks, k):
    """ranks: sorted 1-based ranks of the relevant items (binary relevance)."""
    hits, s = 0, 0.0
    for r in sorted(ranks):
        if r > k:
            break
        hits += 1
        s += hits / r
    return s / min(len(ranks), k)


def ndcg_at_k(ranks, k):
    dcg = sum(1.0 / np.log2(r + 1) for r in ranks if r <= k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(ranks), k)))
    return dcg / idcg if idcg > 0 else 0.0


# %% ------------------------------------------------------------------------
def evaluate_auc(model, data, device="cpu", split="val"):
    """Fast AUC-only evaluation (used for per-epoch model selection)."""
    model.eval()
    H = encode_all_users(model, data, device) if hasattr(model, "encode") else None
    aucs = []
    with torch.no_grad():
        for u in range(data.num_users):
            cand, y, _ = _candidates(data, u, split)
            if len(y) == 0 or y.sum() == 0:
                continue
            scores = _score_candidates(model, data, u, cand, device, H)
            aucs.append(roc_auc_score(y, scores))
    return float(np.mean(aucs))


# %% ------------------------------------------------------------------------
def evaluate_model(model, data, device="cpu", split="test", k=AT_K,
                   example_user=None):
    """Full evaluation. Every user's held-out positives are ranked against ALL
    of their never-interacted items; metrics are averaged over users."""
    model.to(device).eval()
    H = encode_all_users(model, data, device) if hasattr(model, "encode") else None
    aucs, aps, ndcgs, hits, ranks_all = [], [], [], [], []
    example = None
    with torch.no_grad():
        for u in range(data.num_users):
            cand, y, pos_set = _candidates(data, u, split)
            scores = _score_candidates(model, data, u, cand, device, H)
            aucs.append(roc_auc_score(y, scores))
            order = np.argsort(-scores)
            ranks = [i + 1 for i, idx in enumerate(order) if cand[idx] in pos_set]
            ranks_all.extend(ranks)
            aps.append(average_precision_at_k(ranks, k))
            ndcgs.append(ndcg_at_k(ranks, k))
            hits.append(float(any(r <= k for r in ranks)))
            if example_user is not None and u == example_user:
                top = cand[order[:k]]
                example = [(int(iid), float(scores[idx])) for iid, idx in zip(top, order[:k])]
    return {"AUC": float(np.mean(aucs)), f"MAP@{k}": float(np.mean(aps)),
            f"NDCG@{k}": float(np.mean(ndcgs)), f"Hit@{k}": float(np.mean(hits)),
            "median_rank": float(np.median(ranks_all)),
            "example_top10": example}


# %% ------------------------------------------------------------------------
def recommend_top10(model, data, u, device="cpu", k=AT_K):
    """Top-k item ids for user u (used for the qualitative example)."""
    model.eval()
    cand, _, _ = _candidates(data, u, "test")
    H = encode_all_users(model, data, device) if hasattr(model, "encode") else None
    with torch.no_grad():
        scores = _score_candidates(model, data, u, cand, device, H)
    order = np.argsort(-scores)[:k]
    return [(int(cand[i]), float(scores[i])) for i in order]


# %% ------------------------------------------------------------------------
def rank_all_users(model, data, device="cpu", k=AT_K):
    """Top-k unseen items for EVERY user: {user_index: [(item_id, score), ...]}.

    The candidate set of each user is their never-interacted catalogue, i.e.
    the same pool used by the full-set evaluation, so no held-out item can be
    recommended back to its own user.
    """
    model.to(device).eval()
    H = encode_all_users(model, data, device) if hasattr(model, "encode") else None
    ranked = {}
    with torch.no_grad():
        for u in range(data.num_users):
            cand = data.unseen[u].astype(np.int64)
            scores = _score_candidates(model, data, u, cand, device, H)
            order = np.argsort(-scores)[:k]
            ranked[u] = [(int(cand[i]), float(scores[i])) for i in order]
    return ranked
