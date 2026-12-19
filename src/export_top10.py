# %% ------------------------------------------------------------------------
"""Export the Top-10 recommendation list for every user.

The assignment asks for "a Top-10 personalised recommendation list for every
user", not only aggregate metrics, so this module writes one CSV that contains
610 users x 10 ranked, never-interacted movies each:

    results/top10_all_users.csv
    columns: userId, rank, movieId, title, genres, score, model

The module is called by ``run_all.py`` after a model has been trained. It does
not contain model weights, so regenerating the CSV from a clean checkout
requires running the pipeline first:

    python run_all.py

For an already-trained model, call ``export_for_model`` directly.
"""
import csv
from pathlib import Path

from config import AT_K
from evaluate import rank_all_users


# %% ------------------------------------------------------------------------
def write_top10_csv(data, ranked, path, model_name, k=AT_K):
    """Write {user_index: [(item_index, score), ...]} as a flat CSV.

    The file is UTF-8 with BOM so that Excel on Windows shows the Chinese /
    accented movie titles correctly. Users are ordered by their raw userId and
    rows by rank, which makes the file easy to diff between runs.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["userId", "rank", "movieId", "title", "genres",
                         "score", "model"])
        for u in range(data.num_users):
            for rank, (item_idx, score) in enumerate(ranked[u][:k], 1):
                movie_id = int(data.idx2item[item_idx])
                writer.writerow([int(data.idx2user[u]), rank, movie_id,
                                 data.title_of.get(movie_id, ""),
                                 data.genres_of.get(movie_id, ""),
                                 f"{score:.6f}", model_name])
    return path


# %% ------------------------------------------------------------------------
def export_for_model(model, data, model_name, path, device="cpu", k=AT_K):
    """Rank every user with `model` and write the Top-k CSV."""
    ranked = rank_all_users(model, data, device=device, k=k)
    return write_top10_csv(data, ranked, path, model_name, k=k)


if __name__ == "__main__":
    print("Top-10 export requires a trained model. Run `python run_all.py` "
          "or call export_for_model(...) from Python.")
