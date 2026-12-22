"""Reproduce Fig. 4 and S11 from per-seed scores or held-out predictions."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

MODELS = [
    ("NoEmb", "No embeddings", "#d38377"),
    ("Orthrus_100bp", "Orthrus, three windows", "#74a2bd"),
    ("Orthrus_center_100bp", "Orthrus, centre window", "#aaa2cb"),
    ("RNAFM_100bp", "RNA-FM, three windows", "#919191"),
]
FRACTIONS = [0, 0.01, 0.05, 0.10, 0.20, 0.40, 0.80]
KEYS = ["target", "dose", "model", "fraction", "seed"]


def score_predictions(predictions):
    """Lower remaining mRNA indicates stronger knockdown."""
    rows = []
    for key, group in predictions.groupby(KEYS):
        measured = group["measured"].to_numpy()
        predicted = group["predicted"].to_numpy()
        active = measured <= np.median(measured)
        auc = roc_auc_score(active, -predicted)
        rho = spearmanr(measured, predicted).statistic
        rows.append((*key, auc, rho))
    return pd.DataFrame(rows, columns=KEYS + ["auc", "spearman"])


def plot(scores, output, supplement=False):
    if supplement:
        panels = [("ACVR1C", dose) for dose in (0.1, 1, 10)]
        models = MODELS
    else:
        panels = [("ACVR1C", 10), ("JAK1", 2)]
        models = MODELS[:2]

    fig, axes = plt.subplots(len(panels), 2, figsize=(11.6, 10.5 if supplement else 8))
    fig.subplots_adjust(left=.095, right=.986, top=.925, bottom=.18 if supplement else .20,
                        hspace=.48, wspace=.29)
    x = np.arange(len(FRACTIONS))
    width = .8 / len(models)
    for row, (target, dose) in enumerate(panels):
        subset = scores[(scores.target == target) & (scores.dose == dose)]
        for col, metric in enumerate(["auc", "spearman"]):
            ax = axes[row, col]
            for index, (model, name, color) in enumerate(models):
                values = subset[subset.model == model].pivot(index="fraction", columns="seed", values=metric)
                values = values.reindex(FRACTIONS)
                if values.shape[1] != 10 or not np.isfinite(values.to_numpy()).all():
                    raise ValueError(f"Expected ten scores per fraction for {target}, {dose} nM, {model}")
                positions = x + (index - (len(models) - 1) / 2) * width
                ax.bar(positions, values.mean(axis=1), width=width, color=color, label=name,
                       yerr=1.96 * values.sem(axis=1), error_kw={"ecolor": "#444444", "capsize": 2})
            ax.set_xticks(x, [f"{fraction:.0%}" for fraction in FRACTIONS])
            ax.set_ylabel(["Continuous-score AUROC", "Spearman ρ"][col])
            ax.set_title(f"{target} at {dose:g} nM", loc="left", pad=7)
            letter = chr(ord("A") + 2 * row + col)
            ax.text(-.20, 1.08, letter, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=21, fontweight="bold")
            rho_min = -.08 if supplement else -.05
            ax.set_ylim(.4 if col == 0 else rho_min, 1)
            ax.axhline(.5 if col == 0 else 0, color="#aa3838", ls="--", lw=1)
    fig.text(.5, .115 if supplement else .12, "Target-specific training fraction", ha="center", fontsize=17)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Optional CSV of held-out predictions (see README)")
    args = parser.parse_args()
    if args.predictions:
        scores = score_predictions(pd.read_csv(args.predictions))
    else:
        scores = pd.read_csv(Path(__file__).with_name("fig4_scores.csv.gz"))
    args.out.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")
    plt.rcParams.update({"font.size": 14, "axes.labelsize": 16, "axes.titlesize": 19,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 15})
    plot(scores, args.out / "Fig4.png")
    plot(scores, args.out / "S11.png", supplement=True)
