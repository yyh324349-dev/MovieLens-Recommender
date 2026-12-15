# %% ------------------------------------------------------------------------
"""Regenerate results/top10_all_users.csv without re-running the full suite.

The full pipeline (run_all.py) also writes this file, but it takes ~45 min on
CPU because it trains all six models. This script trains only the model you
ask for, checks its metrics against results/metrics.json, and writes the
per-user Top-10 list.

Usage (from the project root):
    python tools/export_top10.py                 # MLP, best model by NDCG@10
    python tools/export_top10.py --model gru-genre
    python tools/export_top10.py --out results/top10_all_users.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import NUM_EPOCHS_MLP, NUM_EPOCHS_SEQ, RESULTS_DIR  # noqa: E402
from data_utils import MovieData, load_raw                       # noqa: E402
from evaluate import evaluate_model                              # noqa: E402
from export_top10 import export_for_model                        # noqa: E402
from models import GRUGenreRecommender, MLPRecommender           # noqa: E402
from train import set_seed, train_mlp, train_seq                 # noqa: E402


# %% ------------------------------------------------------------------------
def build_and_train(kind, data):
    """Train one model with the seed / hyper-parameters used by run_all.py."""
    set_seed()
    if kind == "mlp":
        model = MLPRecommender(data.num_users, data.num_items)
        train_mlp(model, data, epochs=NUM_EPOCHS_MLP)
    else:
        model = GRUGenreRecommender(data.num_items, data.genre_matrix)
        train_seq(model, data, epochs=NUM_EPOCHS_SEQ)
    return model


# %% ------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("mlp", "gru-genre"), default="mlp",
                    help="which model to rank with (default: MLP, best NDCG@10)")
    ap.add_argument("--out", default=str(RESULTS_DIR / "top10_all_users.csv"))
    args = ap.parse_args()

    ratings, movies, _ = load_raw()
    data = MovieData(ratings, movies)
    print(f"data: {data.num_users} users, {data.num_items - 1} items, "
          f"{data.n_train_interactions} train interactions")

    t0 = time.time()
    model = build_and_train(args.model, data)
    print(f"trained in {time.time() - t0:.0f}s")

    metrics = evaluate_model(model, data)
    print(f"AUC {metrics['AUC']:.4f} | MAP@10 {metrics['MAP@10']:.4f} | "
          f"NDCG@10 {metrics['NDCG@10']:.4f}")

    # sanity check against the numbers reported in the paper
    ref = RESULTS_DIR / "metrics.json"
    key = "MLP" if args.model == "mlp" else "GRU+Genre"
    if ref.exists():
        base = json.loads(ref.read_text(encoding="utf-8")).get(key, {})
        if base:
            print(f"metrics.json {key}: AUC {base['AUC']:.4f} | "
                  f"NDCG@10 {base['NDCG@10']:.4f}")

    path = export_for_model(model, data, "MLP" if args.model == "mlp" else "GRU+Genre",
                            Path(args.out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
