# %% ------------------------------------------------------------------------
"""Data loading, id mapping, temporal splitting, sequence construction and negative sampling."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import DATA_DIR, N_TEST, N_VAL


# %% ------------------------------------------------------------------------
def load_raw(data_dir=DATA_DIR):
    """Load the three MovieLens csv files."""
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    movies = pd.read_csv(f"{data_dir}/movies.csv")
    tags = pd.read_csv(f"{data_dir}/tags.csv")
    return ratings, movies, tags


# %% ------------------------------------------------------------------------
class MovieData:
    """Holds id mappings, genre features, chronological per-user sequences and
    the temporal train/val/test split.

    Item id 0 is reserved for <pad> so that sequences can be right-padded.
    """

    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame,
                 n_test: int = N_TEST, n_val: int = N_VAL):
        # --- id mapping: contiguous user ids, item ids shifted by +1 ----------
        self.user2idx = {u: i for i, u in enumerate(sorted(ratings["userId"].unique()))}
        all_items = sorted(set(ratings["movieId"]) | set(movies["movieId"]))
        self.item2idx = {m: i + 1 for i, m in enumerate(all_items)}   # 0 = <pad>
        self.num_users = len(self.user2idx)
        self.num_items = len(all_items) + 1                           # + padding slot
        self.idx2item = {v: k for k, v in self.item2idx.items()}
        self.idx2user = {v: k for k, v in self.user2idx.items()}
        self.title_of = dict(zip(movies["movieId"], movies["title"]))
        self.genres_of = dict(zip(movies["movieId"], movies["genres"]))

        df = ratings.copy()
        df["uid"] = df["userId"].map(self.user2idx)
        df["iid"] = df["movieId"].map(self.item2idx)
        df = df.sort_values(["uid", "timestamp"], kind="mergesort")

        # --- genres: multi-hot matrix over items (row 0 = padding = zeros) ----
        genre_names = sorted({g for s in movies["genres"] for g in str(s).split("|")
                              if g != "(no genres listed)"})
        self.genre_names = genre_names
        g2i = {g: i for i, g in enumerate(genre_names)}
        genre_mat = np.zeros((self.num_items, len(genre_names)), dtype=np.float32)
        for _, row in movies.iterrows():
            iid = self.item2idx.get(row["movieId"])
            if iid is None:
                continue
            for g in str(row["genres"]).split("|"):
                if g in g2i:
                    genre_mat[iid, g2i[g]] = 1.0
        self.genre_matrix = genre_mat

        # --- chronological interaction sequence per user -----------------------
        groups = df.groupby("uid")["iid"].apply(list)
        self.user_events = [np.asarray(groups.get(u, []), dtype=np.int64)
                            for u in range(self.num_users)]
        rating_groups = df.groupby("uid")["rating"].apply(list)
        self.user_rating_events = [
            np.asarray(rating_groups.get(u, []), dtype=np.float32)
            for u in range(self.num_users)]

        # --- temporal split: last N_TEST = test, one before = val -------------
        self.train_seqs, self.val_pos, self.test_pos = [], [], []
        self.train_ratings = []
        for ev, rt in zip(self.user_events, self.user_rating_events):
            n = len(ev)
            n_te = n_test if n >= 8 else 1
            n_va = min(n_val, n - n_te - 1) if n >= n_te + 2 else 0
            self.test_pos.append(ev[-n_te:])
            self.val_pos.append(ev[-n_te - n_va:-n_te] if n_va else np.array([], dtype=np.int64))
            self.train_seqs.append(ev[:n - n_te - n_va])
            self.train_ratings.append(rt[:n - n_te - n_va])

        # --- per-user item pools used for negative sampling and ranking -------
        seen = [np.concatenate([tr, va, te]) for tr, va, te in
                zip(self.train_seqs, self.val_pos, self.test_pos)]
        self.seen_sets = [set(s.tolist()) for s in seen]
        self.unseen = [np.setdiff1d(np.arange(1, self.num_items), s).astype(np.int32)
                       for s in seen]

        # --- per-item rating statistics from the TRAINING interactions only ---
        self._build_rating_stats()

    def _build_rating_stats(self):
        """Features derived from rating statistics (computed on train only).

        Columns: mean rating, rating std, ratio of ratings >= 4, log1p(count).
        The four columns are z-scored over items; row 0 (padding) stays 0.
        Items without training ratings fall back to the global statistics.
        """
        n = self.num_items
        cnt = np.zeros(n); s = np.zeros(n); s2 = np.zeros(n); like = np.zeros(n)
        all_r = np.concatenate(self.train_ratings)
        for items, ratings in zip(self.train_seqs, self.train_ratings):
            for i, r in zip(items, ratings):
                cnt[i] += 1
                s[i] += r
                s2[i] += r * r
                like[i] += float(r >= 4.0)
        gmean = float(all_r.mean())
        gstd = float(all_r.std())
        glike = float((all_r >= 4.0).mean())
        c = np.maximum(cnt, 1)
        mean = np.where(cnt > 0, s / c, gmean)
        std = np.sqrt(np.maximum(np.where(cnt > 0, s2 / c - mean ** 2, gstd ** 2), 0.0))
        like_ratio = np.where(cnt > 0, like / c, glike)
        logc = np.log1p(cnt)
        raw = np.stack([mean, std, like_ratio, logc], axis=1).astype(np.float32)
        mu = raw[1:].mean(0)
        sd = raw[1:].std(0) + 1e-6
        self.rating_stats = ((raw - mu) / sd).astype(np.float32)
        self.rating_stats[0] = 0.0
        self.rating_stats_columns = ["mean_rating", "std_rating",
                                     "like_ratio", "log_count"]
        self.global_rating_mean = gmean

    # ------------------------------------------------------------------ utils
    @property
    def n_train_interactions(self):
        return int(sum(len(s) for s in self.train_seqs))

    def sparsity(self):
        n = self.num_users * (self.num_items - 1)
        return 1.0 - self.n_train_interactions / n


# %% ------------------------------------------------------------------------
class MLPPairDataset(Dataset):
    """(user, item, label) point-wise pairs; negatives are re-sampled every epoch.

    `extra_pairs` are additional positives synthesised by the GAN bonus.  A
    triple `(user, item, rating)` also carries a sample weight equal to
    rating / mean_train_rating, so synthetic rating values actually shape the
    training objective; a plain `(user, item)` pair gets weight 1.
    """

    def __init__(self, data: MovieData, neg_per_pos: int, seed: int = 0,
                 extra_pairs=None):
        pairs = [(u, i) for u, seq in enumerate(data.train_seqs) for i in seq]
        weights = [1.0] * len(pairs)
        if extra_pairs:
            mean_r = getattr(data, "global_rating_mean", 3.5)
            for p in extra_pairs:
                if len(p) == 3:
                    u, i, r = p
                    pairs.append((u, i))
                    weights.append(float(r) / mean_r)
                else:
                    pairs.append((p[0], p[1]))
                    weights.append(1.0)
        self.users = np.array([p[0] for p in pairs], dtype=np.int64)
        self.items = np.array([p[1] for p in pairs], dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.data = data
        self.neg = neg_per_pos
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.users) * (1 + self.neg)

    def __getitem__(self, idx):
        n = self.neg + 1
        slot, k = idx % n, idx // n
        u, pos = self.users[k], self.items[k]
        if slot == 0:
            return u, pos, 1.0, float(self.weights[k])
        if u < len(self.data.unseen):                  # real user: unseen pool
            pool = self.data.unseen[u]
            return u, int(pool[self.rng.integers(len(pool))]), 0.0, 1.0
        # synthetic (GAN) user: uniform over the catalogue; collisions are noise
        return u, int(self.rng.integers(1, self.data.num_items)), 0.0, 1.0


# %% ------------------------------------------------------------------------
class SeqDataset(Dataset):
    """Next-item training samples: one sample for every position of every user's
    history, i.e. (recent history -> next item). Inputs are truncated to the
    most recent `max_len` interactions.
    """

    def __init__(self, data: MovieData, max_len: int):
        self.data = data
        self.max_len = max_len
        users, ends = [], []
        for u, seq in enumerate(data.train_seqs):
            users.extend([u] * (len(seq) - 1))
            ends.extend(range(1, len(seq)))
        self.users = np.asarray(users, dtype=np.int64)
        self.ends = np.asarray(ends, dtype=np.int64)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u, t = self.users[idx], self.ends[idx]
        seq = self.data.train_seqs[u]
        lo = max(0, t - self.max_len)
        return seq[lo:t], int(seq[t]), int(u)


# %% ------------------------------------------------------------------------
def collate_seq(batch):
    """Pad variable-length sequences with 0 (= <pad>) and stack targets."""
    seqs, targets, users = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.int64)
    seqs = torch.nn.utils.rnn.pad_sequence(
        [torch.as_tensor(np.asarray(s), dtype=torch.int64) for s in seqs],
        batch_first=True)
    return (seqs, lengths, torch.tensor(targets, dtype=torch.int64),
            torch.tensor(users, dtype=torch.int64))


# %% ------------------------------------------------------------------------
def sample_negatives(data: MovieData, users: np.ndarray, n: int, rng) -> np.ndarray:
    """Sample n unseen negatives per user (vectorised over one batch)."""
    lens = np.fromiter((len(data.unseen[u]) for u in users),
                       dtype=np.int64, count=len(users))
    picks = (rng.random((len(users), n)) * lens[:, None]).astype(np.int64)
    return np.stack([data.unseen[u][p] for u, p in zip(users, picks)])
