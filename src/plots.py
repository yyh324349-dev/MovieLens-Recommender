# %% ------------------------------------------------------------------------
"""Comparison figures shared by the experiment runner and the notebook."""
import matplotlib.pyplot as plt

from config import AT_K


# %% ------------------------------------------------------------------------
def plot_loss_curves(results):
    """Training BCE loss per epoch for every model.

    Sized for the 13 cm print width used in the report so that the tick
    labels do not end up at 5 pt on paper.
    """
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for name, m in results.items():
        curve = m.get("loss_curve") or []
        if curve:
            ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=3,
                    lw=1.2, label=name)
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Training BCE loss", fontsize=8)
    ax.set_title("Training loss curves", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# %% ------------------------------------------------------------------------
def plot_metric_bars(results, metrics=("AUC", f"MAP@{AT_K}", f"NDCG@{AT_K}")):
    """Grouped bars: one subplot per metric, one bar per model.

    The three panels are printed across the full 16 cm text width; drawing them
    at 6.4 x 2.2 inches keeps the 7 pt tick labels and value annotations legible.
    """
    names = list(results.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.4, 2.3))
    if len(metrics) == 1:
        axes = [axes]
    for ax, met in zip(axes, metrics):
        vals = [results[n].get(met, 0.0) for n in names]
        ax.bar(range(len(names)), vals, color="#4C72B0", width=0.7)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=6.5)
        ax.set_title(met, fontsize=8.5)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.grid(alpha=0.3, axis="y")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    return fig
