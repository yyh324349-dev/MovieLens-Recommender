# %% ------------------------------------------------------------------------
"""PyTorch model definitions: MLP (NCF baseline), 1D-CNN, GRU, SASRec-lite,
and a GRU variant fused with movie-genre side information."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DROPOUT, EMB_DIM, MAX_SEQ_LEN, NUM_HEADS_SASREC, NUM_LAYERS_SASREC


# %% ------------------------------------------------------------------------
class SeqRecommender(nn.Module):
    """Common interface for sequence models.

    A sequence model first `encode`s a user's interaction history into one
    vector h, then scores candidate items by the inner product between h and
    the item embeddings (weight tying, as in SASRec).
    """

    def __init__(self, num_items: int, emb_dim: int = EMB_DIM):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, emb_dim, padding_idx=0)

    def encode(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """seq: [B, L] padded item ids; lengths: [B]. Returns h: [B, D]."""
        raise NotImplementedError

    def score_items(self, h: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Inner-product scores. items: [B] -> returns [B]; items: [B, n] -> [B, n]."""
        E = self.item_emb(items)
        if items.dim() == 1:
            return (h * E).sum(-1)
        return (h.unsqueeze(1) * E).sum(-1)

    def score_all(self, h: torch.Tensor) -> torch.Tensor:
        """Scores against every real item at once. Returns [B, num_items-1]
        aligned with global item ids 1..num_items-1."""
        return h @ self.item_emb.weight[1:].T


# %% ------------------------------------------------------------------------
class MLPRecommender(nn.Module):
    """Neural collaborative filtering baseline: user & item embeddings are
    concatenated and passed through a small MLP classifier (point-wise)."""

    def __init__(self, num_users: int, num_items: int,
                 emb_dim: int = EMB_DIM, hidden=(64, 32)):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        layers, d = [], 2 * emb_dim
        for h_dim in hidden:
            layers += [nn.Linear(d, h_dim), nn.ReLU()]
            d = h_dim
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_emb(users), self.item_emb(items)], dim=-1)
        return self.mlp(x).squeeze(-1)                 # logits

    def score_pairs(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.forward(users, items)


# %% ------------------------------------------------------------------------
class CNNRecommender(SeqRecommender):
    """1D-CNN over the item-embedding sequence: two conv layers with kernel 3
    capture local interest patterns, global max-pooling keeps the strongest."""
    PAD_MASK = -1e4   # additive value used to hide padded positions before pooling

    def __init__(self, num_items: int, emb_dim: int = EMB_DIM, dropout: float = DROPOUT):
        super().__init__(num_items, emb_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)

    def encode(self, seq, lengths):
        x = self.item_emb(seq).transpose(1, 2)          # [B, D, L]
        x = self.conv(x)                                # [B, D, L]
        pad = torch.arange(x.size(-1), device=x.device)[None, :] >= lengths[:, None]
        x = x.masked_fill(pad.unsqueeze(1), self.PAD_MASK)
        return self.dropout(x.max(dim=-1).values)       # global max pool over time


# %% ------------------------------------------------------------------------
class GRURecommender(SeqRecommender):
    """GRU over the item-embedding sequence; the hidden state after the last
    valid step summarises the user's long-term interest evolution."""

    def __init__(self, num_items: int, emb_dim: int = EMB_DIM,
                 num_layers: int = 1, dropout: float = DROPOUT):
        super().__init__(num_items, emb_dim)
        self.gru = nn.GRU(emb_dim, emb_dim, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)

    def encode(self, seq, lengths):
        out, _ = self.gru(self.item_emb(seq))           # [B, L, D]
        h = out[torch.arange(out.size(0)), lengths - 1]  # state after last real step
        return self.dropout(h)


# %% ------------------------------------------------------------------------
class GRUGenreRecommender(GRURecommender):
    """Side-information fusion (bonus): the representation of each item is
    its CF embedding plus a learned projection of the genre multi-hot vector
    and a learned projection of the item's rating statistics (mean rating,
    rating std, like ratio, log count).  Both projections start at zero so
    training begins from the pure-CF model and smoothly absorbs side info."""

    def __init__(self, num_items: int, genre_matrix, emb_dim: int = EMB_DIM,
                 num_layers: int = 1, dropout: float = DROPOUT,
                 stats_matrix=None):
        super().__init__(num_items, emb_dim, num_layers, dropout)
        self.register_buffer("genres", torch.as_tensor(genre_matrix, dtype=torch.float32))
        self.genre_proj = nn.Linear(genre_matrix.shape[1], emb_dim, bias=False)
        nn.init.zeros_(self.genre_proj.weight)
        self.stats_proj = None
        if stats_matrix is not None:
            self.register_buffer("rating_stats", torch.as_tensor(stats_matrix, dtype=torch.float32))
            self.stats_proj = nn.Linear(stats_matrix.shape[1], emb_dim, bias=False)
            nn.init.zeros_(self.stats_proj.weight)

    def fused_item_emb(self):
        e = self.item_emb.weight + self.genre_proj(self.genres)
        if self.stats_proj is not None:
            e = e + self.stats_proj(self.rating_stats)
        return e

    def encode(self, seq, lengths):
        out, _ = self.gru(F.embedding(seq, self.fused_item_emb()))
        h = out[torch.arange(out.size(0)), lengths - 1]
        return self.dropout(h)

    def score_items(self, h, items):
        E = self.fused_item_emb()
        if items.dim() == 1:
            return (h * E[items]).sum(-1)
        return (h.unsqueeze(1) * E[items]).sum(-1)

    def score_all(self, h):
        return h @ self.fused_item_emb()[1:].T


# %% ------------------------------------------------------------------------
class TransformerRecommender(SeqRecommender):
    """Lightweight SASRec: item embeddings (scaled by sqrt(d)) plus learned
    positional embeddings, passed through causal self-attention blocks; the
    hidden state at the last valid position scores all candidate items."""

    def __init__(self, num_items: int, emb_dim: int = EMB_DIM,
                 num_layers: int = NUM_LAYERS_SASREC,
                 num_heads: int = NUM_HEADS_SASREC,
                 max_len: int = MAX_SEQ_LEN, dropout: float = DROPOUT):
        super().__init__(num_items, emb_dim)
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        self.max_len = max_len
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=num_heads, dim_feedforward=emb_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)

    def encode(self, seq, lengths):
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device)
        x = self.item_emb(seq) * (self.item_emb.embedding_dim ** 0.5) \
            + self.pos_emb(pos)[None]
        # additive float causal mask: -inf forbids attending to future positions
        causal = torch.triu(torch.full((L, L), float("-inf"), device=seq.device), 1)
        x = self.encoder(x, mask=causal)
        h = x[torch.arange(B), lengths - 1]
        return self.dropout(h)

    # --- cosine scoring -------------------------------------------------------
    # With a tied output layer the unbounded user vector h and the item
    # embeddings reinforce each other (both are pulled toward one another for
    # positives), which makes the logit scale run away. Normalising both sides
    # bounds the scores to [-1, 1] and removes the scale game entirely; the
    # model can then only separate items by DIRECTION, which is exactly the
    # ranking objective we care about.

    def score_items(self, h, items):
        E = F.normalize(self.item_emb(items), dim=-1)
        h = F.normalize(h, dim=-1)
        if items.dim() == 1:
            return (h * E).sum(-1)
        return (h.unsqueeze(1) * E).sum(-1)

    def score_all(self, h):
        E = F.normalize(self.item_emb.weight[1:], dim=-1)
        return F.normalize(h, dim=-1) @ E.T
