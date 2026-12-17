# %% ------------------------------------------------------------------------
"""Bonus experiment: a GAN that synthesises artificial user rating sequences
for data augmentation.

Design
------
* Real users are represented as sparse multi-hot "profile" vectors over the
  whole item catalogue (1 = interacted).
* The Generator maps a noise vector to a user interest vector u and scores it
  against a (frozen, pre-trained) item-embedding table: profile = sigmoid(u @ E^T).
  This mirrors the scoring function of the recommender itself, so generated
  profiles live on the same manifold the models are learned on.
* The Discriminator is an MLP judging real vs. generated profiles.
* Synthetic users are formed from the top-k items of a generated profile
  (k drawn from the empirical user-history-length distribution).  Each
  generated interaction is assigned a rating in 0.5..5.0 sampled from a
  smoothed empirical rating distribution of that item (training data only),
  so every synthetic user is a rated history ``(item, rating)*``.
* The rated synthetic histories are added to the MLP training pairs and the
  rating value is used as a sample weight (rating / mean train rating);
  the effect on AUC / MAP@10 / NDCG@10 is measured.
"""
import numpy as np
import torch
import torch.nn as nn

from config import GAN_EPOCHS, GAN_NOISE_DIM, GAN_SYNTH_USERS


# %% ------------------------------------------------------------------------
class Generator(nn.Module):
    """Noise -> user interest vector -> full-catalogue preference profile."""

    def __init__(self, item_emb_weight, noise_dim=GAN_NOISE_DIM, hidden=128):
        super().__init__()
        # frozen item-embedding table transposed: [emb_dim, num_items-1]
        self.register_buffer("E", item_emb_weight.detach().clone().T)
        self.mlp = nn.Sequential(
            nn.Linear(noise_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2))
        self.to_user = nn.Linear(hidden, self.E.shape[0])       # -> interest vector
        self.logit_scale = nn.Parameter(torch.tensor(1.0))       # calibrates density
        self.logit_bias = nn.Parameter(torch.tensor(-3.0))       # sigmoid(-3) ~ 0.05

    def forward(self, z):
        u = self.to_user(self.mlp(z))                 # [B, emb_dim]
        return torch.sigmoid(self.logit_scale * (u @ self.E) + self.logit_bias)


# %% ------------------------------------------------------------------------
class Discriminator(nn.Module):
    """Profile vector -> real / fake logit."""

    def __init__(self, num_inputs, hidden=(256, 64)):
        super().__init__()
        dims = [num_inputs, *hidden, 1]
        layers = []
        for a, b in zip(dims[:-2], dims[1:-1]):
            layers += [nn.Linear(a, b), nn.LeakyReLU(0.2), nn.Dropout(0.3)]
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# %% ------------------------------------------------------------------------
def real_profiles(data):
    """[num_users, num_items-1] float32 matrix; column j = item id j+1."""
    P = np.zeros((data.num_users, data.num_items - 1), dtype=np.float32)
    for u, seq in enumerate(data.train_seqs):
        P[u, np.asarray(seq, dtype=np.int64) - 1] = 1.0
    return P


# %% ------------------------------------------------------------------------
def train_gan(data, device="cpu", epochs=GAN_EPOCHS, batch_size=128,
              item_emb_weight=None, log=print):
    """Adversarial training with label smoothing on the real class.

    `item_emb_weight` ([num_items-1, emb_dim]) are pre-trained item embeddings,
    e.g. taken from the trained GRU; a random frozen table is used if omitted.
    """
    from config import EMB_DIM

    if item_emb_weight is None:
        item_emb_weight = torch.randn(data.num_items - 1, EMB_DIM) * 0.02
    P = torch.as_tensor(real_profiles(data))
    G = Generator(item_emb_weight).to(device)
    D = Discriminator(P.shape[1]).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    crit = torch.nn.BCEWithLogitsLoss()
    n = P.shape[0]
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        d_loss = g_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            real = P[perm[s:s + batch_size]].to(device)
            z = torch.randn(len(real), GAN_NOISE_DIM, device=device)
            fake = G(z)
            # instance noise keeps the discriminator from becoming too strong
            noise = lambda t: t + 0.1 * torch.randn_like(t)
            # --- discriminator step -----------------------------------------
            lossD = (crit(D(noise(real)), torch.full((len(real),), 0.9, device=device))
                     + crit(D(noise(fake.detach())), torch.zeros(len(real), device=device)))
            optD.zero_grad(); lossD.backward(); optD.step()
            # --- generator step ----------------------------------------------
            lossG = crit(D(noise(fake)), torch.ones(len(real), device=device))
            optG.zero_grad(); lossG.backward(); optG.step()
            d_loss += lossD.item(); g_loss += lossG.item(); steps += 1
        if ep % max(1, epochs // 10) == 0 or ep == 1:
            log(f"  GAN epoch {ep:3d}/{epochs} | D {d_loss / steps:.3f} "
                f"| G {g_loss / steps:.3f}")
    return G


# %% ------------------------------------------------------------------------
def _rating_histograms(data):
    """Per-item counts of the 10 rating values (0.5, 1.0, ..., 5.0) in train."""
    values = np.arange(0.5, 5.01, 0.5).astype(np.float32)
    hist = np.zeros((data.num_items, len(values)), dtype=np.float32)
    for items, ratings in zip(data.train_seqs, data.train_ratings):
        for i, r in zip(items, ratings):
            hist[int(i), int(round((float(r) - 0.5) * 2))] += 1.0
    return values, hist


def generate_synthetic(G, data, n_users=GAN_SYNTH_USERS, seed=0, alpha=5.0):
    """Sample synthetic users together with their ratings.

    Returns a list of ``(synthetic_uid, item_id, rating)`` triples usable
    directly as ``extra_pairs``.  The movie list comes from the GAN profile
    (top-k items, k from the empirical user-length distribution); each movie
    is then given a rating in {0.5, 1.0, ..., 5.0} sampled from that item's
    empirical training rating distribution, smoothed with the global rating
    prior (pseudo-count ``alpha``).
    """
    rng = np.random.default_rng(seed)
    values, hist = _rating_histograms(data)
    global_hist = hist.sum(0)
    prior = global_hist / global_hist.sum()
    lengths = [max(5, min(len(s), 300)) for s in data.train_seqs]
    triples = []
    with torch.no_grad():
        z_all = torch.randn(n_users, GAN_NOISE_DIM)
        probs = G(z_all).cpu().numpy()                       # [n_users, num_items-1]
    for j in range(n_users):
        uid = data.num_users + j                             # fresh id space
        k = int(lengths[rng.integers(len(lengths))])
        top = np.argsort(-probs[j])[:k] + 1                  # back to item ids
        for i in top:
            p = hist[int(i)] + alpha * prior
            p = p / p.sum()
            rating = float(rng.choice(values, p=p))
            triples.append((uid, int(i), rating))
    return triples
