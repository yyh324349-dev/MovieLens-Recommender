# %% ------------------------------------------------------------------------
"""Exploratory data analysis: rating distribution, user activity, item
popularity (long tail), genres and temporal coverage. Functions return
matplotlib figures so both the notebook and scripts can render/save them."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_utils import load_raw

# The four EDA panels are printed side by side at ~7.8 cm wide in the report,
# so the figures are drawn close to their physical size: shrinking a 5 inch
# figure to 3 inch would scale 8 pt labels down to ~5 pt and become unreadable.
plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
})


# %% ------------------------------------------------------------------------
def plot_rating_distribution(ratings):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    counts = ratings["rating"].value_counts().sort_index()
    ax.bar([f"{v:.1f}" for v in counts.index], counts.values, color="#4C72B0")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.set_title("Rating distribution")
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def plot_user_activity(ratings):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    per_user = ratings.groupby("userId").size()
    ax.hist(per_user, bins=40, color="#55A868")
    ax.set_xlabel("Ratings per user")
    ax.set_ylabel("Users")
    ax.set_title(f"User activity (mean {per_user.mean():.0f}, min {per_user.min()}, max {per_user.max()})")
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def plot_item_popularity(ratings):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    per_item = ratings.groupby("movieId").size().sort_values(ascending=False)
    ax.plot(np.arange(1, len(per_item) + 1), per_item.values, color="#C44E52")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Movie rank (by rating count)")
    ax.set_ylabel("Rating count")
    ax.set_title("Long-tail item popularity")
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def plot_genre_counts(movies):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    genres = movies["genres"].str.split("|").explode()
    genres = genres[genres != "(no genres listed)"]
    counts = genres.value_counts().sort_values()
    ax.barh(counts.index, counts.values, color="#8172B2")
    ax.set_xlabel("Movies")
    ax.set_title("Genre frequency")
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def plot_ratings_over_time(ratings):
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    years = pd.to_datetime(ratings["timestamp"], unit="s").dt.year
    counts = years.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#CCB974")
    ax.set_xlabel("Year of rating")
    ax.set_ylabel("Count")
    ax.set_title("Ratings over time")
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def run_eda(ratings, movies, save_dir=None):
    """Render all EDA figures (and optionally save them) and return key stats."""
    figs = {
        "eda_rating_distribution.png": plot_rating_distribution(ratings),
        "eda_user_activity.png": plot_user_activity(ratings),
        "eda_item_popularity.png": plot_item_popularity(ratings),
        "eda_genre_counts.png": plot_genre_counts(movies),
        "eda_ratings_over_time.png": plot_ratings_over_time(ratings),
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(save_dir / name, dpi=300, bbox_inches="tight")
    per_user = ratings.groupby("userId").size()
    per_item = ratings.groupby("movieId").size()
    stats = {
        "n_users": int(ratings["userId"].nunique()),
        "n_movies_rated": int(ratings["movieId"].nunique()),
        "n_ratings": int(len(ratings)),
        "avg_ratings_per_user": float(per_user.mean()),
        "avg_ratings_per_movie": float(per_item.mean()),
        "sparsity_pct": 100.0 * (1 - len(ratings) /
                                 (ratings["userId"].nunique() * ratings["movieId"].nunique())),
        "rating_mean": float(ratings["rating"].mean()),
    }
    return figs, stats


# %% ------------------------------------------------------------------------
if __name__ == "__main__":                     # quick standalone check
    r, m, _ = load_raw()
    figs, stats = run_eda(r, m, save_dir=None)
    print(stats)
