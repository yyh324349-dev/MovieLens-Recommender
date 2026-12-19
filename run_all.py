# %% ------------------------------------------------------------------------
"""End-to-end experiment runner (PyCharm: right-click -> Run 'run_all').

Pipeline: EDA -> temporal split -> train & evaluate
MLP / 1D-CNN / GRU / SASRec-lite / GRU+SideInfo -> GAN rating-sequence bonus ->
save metrics (results/metrics.json) and figures (results/figs/).

Set the environment variable QUICK=1 for a fast smoke-test (1 epoch each).
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
from config import (FIG_DIR, GAN_EPOCHS, GAN_SYNTH_USERS, NUM_EPOCHS_MLP,
                    NUM_EPOCHS_SEQ, RESULTS_DIR)
import matplotlib.pyplot as plt
from data_utils import MovieData, load_raw
from eda import run_eda
from evaluate import evaluate_model, recommend_top10
from export_top10 import export_for_model
from gan import generate_synthetic, train_gan
from models import (CNNRecommender, GRUGenreRecommender, GRURecommender,
                    MLPRecommender, TransformerRecommender)
from plots import plot_loss_curves, plot_metric_bars
from train import set_seed, train_mlp, train_seq


# %% ------------------------------------------------------------------------
def run_experiments(device="cpu", log=print, quick=False):
    """Train and evaluate every model; returns (results, data, trained)."""
    ep_mlp = 1 if quick else NUM_EPOCHS_MLP
    ep_seq = 1 if quick else NUM_EPOCHS_SEQ

    ratings, movies, _ = load_raw()
    run_eda(ratings, movies, save_dir=FIG_DIR)
    plt.close("all")
    data = MovieData(ratings, movies)
    log(f"data: {data.num_users} users, {data.num_items - 1} items, "
        f"{data.n_train_interactions} train interactions, "
        f"sparsity {data.sparsity() * 100:.2f}%")

    results, trained = {}, {}
    specs = [
        ("MLP", lambda: MLPRecommender(data.num_users, data.num_items), "mlp", {}),
        ("1D-CNN", lambda: CNNRecommender(data.num_items), "seq", {}),
        ("GRU", lambda: GRURecommender(data.num_items), "seq", {}),
        ("SASRec-lite", lambda: TransformerRecommender(data.num_items), "seq", {}),
        ("GRU+SideInfo", lambda: GRUGenreRecommender(
            data.num_items, data.genre_matrix, stats_matrix=data.rating_stats), "seq", {}),
    ]
    for name, ctor, kind, tkwargs in specs:
        log(f"[{name}]")
        set_seed()
        model = ctor()
        t0 = time.time()
        hist = (train_mlp(model, data, device, epochs=ep_mlp, log=log, **tkwargs)
                if kind == "mlp" else
                train_seq(model, data, device, epochs=ep_seq, log=log, **tkwargs))
        train_s = time.time() - t0
        t0 = time.time()
        metrics = evaluate_model(model, data, device=device, example_user=0)
        eval_s = time.time() - t0
        metrics.update({"train_time_s": round(train_s, 1),
                        "eval_time_s": round(eval_s, 1),
                        "loss_curve": hist if isinstance(hist, list) else hist["loss"]})
        if isinstance(hist, dict):
            metrics["val_auc_curve"] = hist["val_auc"]
        results[name] = metrics
        trained[name] = model
        log(f"  -> AUC {metrics['AUC']:.4f} | MAP@10 {metrics['MAP@10']:.4f} "
            f"| NDCG@10 {metrics['NDCG@10']:.4f} | train {train_s:.0f}s "
            f"| eval {eval_s:.0f}s")

    # ---------------- bonus: GAN-based data augmentation ----------------------
    log("[GAN augmentation (bonus)]")
    set_seed()
    G = train_gan(data, device, epochs=30 if quick else GAN_EPOCHS,
                  item_emb_weight=trained["GRU"].item_emb.weight[1:], log=log)
    extra_pairs = generate_synthetic(G, data)
    syn_r = np.array([r for _, _, r in extra_pairs], dtype=np.float32)
    log(f"  generated {GAN_SYNTH_USERS} synthetic users "
        f"({len(extra_pairs)} rated interactions, mean rating {syn_r.mean():.2f}, "
        f"range {syn_r.min():.1f}-{syn_r.max():.1f})")
    set_seed()
    mlp_aug = MLPRecommender(data.num_users + GAN_SYNTH_USERS, data.num_items)
    t0 = time.time()
    hist = train_mlp(mlp_aug, data, device, epochs=ep_mlp,
                     extra_pairs=extra_pairs, log=log)
    train_s = time.time() - t0
    t0 = time.time()
    metrics = evaluate_model(mlp_aug, data, device=device)
    eval_s = time.time() - t0
    metrics.update({"train_time_s": round(train_s, 1),
                    "eval_time_s": round(eval_s, 1),
                    "loss_curve": hist if isinstance(hist, list) else hist["loss"]})
    metrics["synthetic"] = {"users": GAN_SYNTH_USERS,
                            "interactions": len(extra_pairs),
                            "mean_rating": round(float(syn_r.mean()), 3),
                            "min_rating": float(syn_r.min()),
                            "max_rating": float(syn_r.max()),
                            "rating_weight": "rating / mean_train_rating"}
    results["MLP+GAN"] = metrics
    trained["MLP+GAN"] = mlp_aug
    log(f"  -> AUC {metrics['AUC']:.4f} | MAP@10 {metrics['MAP@10']:.4f} "
        f"| NDCG@10 {metrics['NDCG@10']:.4f}")
    return results, data, trained


# %% ------------------------------------------------------------------------
def main():
    quick = os.environ.get("QUICK", "") == "1"
    device = os.environ.get("DEVICE", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device {device!r} is unavailable, using 'cpu'")
        device = "cpu"
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    results, data, trained = run_experiments(device=device, quick=quick)

    # persist metrics & curves
    serialisable = {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(serialisable, indent=2, ensure_ascii=False), encoding="utf-8")

    # comparison figures
    plot_loss_curves(results).savefig(FIG_DIR / "loss_curves.png", dpi=300)
    plot_metric_bars(results).savefig(FIG_DIR / "metric_bars.png", dpi=300)
    plt.close("all")

    # qualitative top-10 example from the best model by NDCG@10
    best = max(results, key=lambda n: results[n]["NDCG@10"])
    top10 = recommend_top10(trained[best], data, u=0)
    lines = [f"Best model by NDCG@10: {best}",
             f"Top-10 recommendations for user index 0 "
             f"(raw userId {data.idx2user[0]}):", ""]
    hist_titles = [data.title_of.get(int(data.idx2item[i]), "?")
                   for i in data.train_seqs[0][-5:]]
    lines.append("User's last-5 history: " + " | ".join(hist_titles))
    lines.append("")
    for rank, (iid, score) in enumerate(top10, 1):
        title = data.title_of.get(int(data.idx2item[iid]), "?")
        lines.append(f"{rank:2d}. {title}  (score {score:.4f})")
    (RESULTS_DIR / "top10_example.txt").write_text("\n".join(lines), encoding="utf-8")

    # deliverable: a Top-10 list for EVERY user (610 users x 10 rows)
    csv_path = export_for_model(trained[best], data, best,
                                RESULTS_DIR / "top10_all_users.csv")
    print(f"per-user Top-10 list saved to {csv_path}")

    # console summary
    header = f"{'model':<12} {'AUC':>7} {'MAP@10':>8} {'NDCG@10':>8} {'Hit@10':>8} {'train_s':>8}"
    print("\n" + header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<12} {m['AUC']:>7.4f} {m['MAP@10']:>8.4f} "
              f"{m['NDCG@10']:>8.4f} {m['Hit@10']:>8.4f} {m['train_time_s']:>8.1f}")
    print(f"\nartifacts saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
