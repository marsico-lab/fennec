"""Render the three CMsiRNAdb manuscript figures from the frozen plot data."""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE = "#2a78d6", "#eb6834"
GRID = "#e4e3df"
DEFAULT_DURATION_H = 24.0
SUPP_PANEL, SUPP_GREY = "#f5f5f5", "#808080"
SUPP_TEAL = "#44abbc"
SUPP_RAMP = ["#a9dbe4", "#6cc3d1", "#44abbc", "#2b7f8d", "#17505a"]
GREY_BAR = "#777777"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.linewidth": 1.0, "figure.dpi": 200,
})


INTAKE_GROUPS = [
    ("Out of scope by design (in-vivo)", ["in_vivo"]),
    ("Chemistry absent or unmappable", ["no_chemistry", "chem_refused", "not_encodable"]),
    ("Outside encoder bounds (>24 residues)", ["too_long"]),
    ("Label, sequence or transcript missing", ["label", "no_raw_sequence", "no_mrna"]),
    ("Fails manuscript quality control", ["qc_no_site", "qc_concentration", "qc_pairing",
                                          "qc_short_strand", "qc_low_modification"]),
]


def plot_intake(qc, output):
    drops = qc["dropped"]
    usable = qc["rows"]
    total_rows = usable + sum(drops.values())
    grouped = [(label, sum(drops.get(k, 0) for k in keys)) for label, keys in INTAKE_GROUPS]
    grouped = sorted([(a, b) for a, b in grouped if b > 0], key=lambda kv: kv[1])

    n = usable
    band = qc["target"]
    pb = qc["pair"]
    blocks = [
        ("Guide vs target transcript",
         [("Exact site", int(band.get("exact", 0))),
          ("1-2 mismatches", int(band.get("1-2 mismatches", 0))),
          ("3-6 mismatches", int(band.get("3-6 mismatches", 0))),
          ("At chance (7-8)", int(band.get("at chance (7-8)", 0))),
          ("No site (9+)", int(band.get("no site (9+)", 0)))]),
        ("Guide vs passenger strand",
         [("Perfect complement", int(pb.get("perfect", 0))),
          ("95-99%", int(pb.get("95-99%", 0))),
          ("90-95%", int(pb.get("90-95%", 0))),
          ("<90%", int(pb.get("80-90%", 0)) + int(pb.get("<80%", 0)))]),
        ("Assay metadata",
         [("Dose and duration reported",
           n - qc["duration"] - qc["dose_only"]),
          (f"Duration defaulted ({DEFAULT_DURATION_H:g} h)", qc["duration"]),
          ("Dose defaulted (1 nM)",
           qc["dose_only"])]),
    ]

    def supp_axes(ax):
        ax.set_facecolor(SUPP_PANEL)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=3, width=0.8, labelsize=8.5, colors="#333333")

    with plt.rc_context({"savefig.facecolor": "white", "figure.facecolor": "white",
                         "axes.titleweight": "normal", "text.color": "#222222",
                         "savefig.pad_inches": 0.28}):
        fig = plt.figure(figsize=(12.2, 4.6))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.3], wspace=0.26, hspace=0.86)
        axa = fig.add_subplot(gs[:, 0])

        names = [a for a, _ in grouped] + ["Usable for training"]
        vals = [b for _, b in grouped] + [usable]
        cols = [SUPP_GREY] * len(grouped) + [SUPP_TEAL]
        axa.barh(range(len(vals)), vals, color=cols, height=0.68, zorder=3)
        for i, v in enumerate(vals):
            axa.text(v + total_rows * 0.015, i, f"{v:,} ({100 * v / total_rows:.1f}%)",
                     va="center", fontsize=8, color="#333333")
        axa.set_yticks(range(len(names)),
                       ["\n".join(textwrap.wrap(n, 22)) for n in names],
                       fontsize=8.5)
        axa.set_xlim(0, max(vals) * 1.34)
        axa.set_xlabel("rows", fontsize=8.5)
        supp_axes(axa)

        axes_r = []
        for bi, (name, parts) in enumerate(blocks):
            ax = fig.add_subplot(gs[bi, 1])
            axes_r.append(ax)
            left = 0.0
            for (lab, v), c in zip(parts, SUPP_RAMP):
                ax.barh([0], [100 * v / n], left=left, color=c, height=0.85, zorder=3,
                        label=f"{lab} — {100 * v / n:.1f}%")
                left += 100 * v / n
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.6, 0.6)
            ax.set_yticks([])
            ax.set_xticks([0, 25, 50, 75, 100] if bi == len(blocks) - 1 else [])
            if bi == len(blocks) - 1:
                ax.set_xlabel("% of usable rows", fontsize=8.5)
            ax.set_title(name, fontsize=10, loc="left")
            supp_axes(ax)
            ax.legend(loc="center left", bbox_to_anchor=(1.018, 0.5), frameon=False,
                      fontsize=7.8, handlelength=1.0, handleheight=1.0,
                      labelspacing=0.34, borderpad=0.0)

        pb = axes_r[0].get_position()
        letter_y, title_y = pb.y1 + 0.120, pb.y1 + 0.066
        heads = ((0.012, "A", f"CMsiRNAdb intake ({total_rows:,} rows)"),
                 (pb.x0 - 0.034, "B", f"Residual quality of the {n:,} retained rows"))
        for x, ch, title in heads:
            fig.text(x, letter_y, ch, fontsize=15, fontweight="bold",
                     va="bottom", ha="left")
            fig.text(x, title_y, title, fontsize=10, va="bottom", ha="left")

        fig.savefig(output / "S2.png", bbox_inches="tight")
        fig.savefig(output / "S2.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_transfer(bars, output):
    lo, hi = 0.14, 0.55
    labels = ["publication\n→ publication", "CMsiRNAdb\n→ CMsiRNAdb",
              "CMsiRNAdb\n→ publication*", "publication\n→ CMsiRNAdb*",
              "both\ncorpora", "publication\nonly", "CMsiRNAdb\nonly"]
    categories = [(label, [bar]) for label, bar in zip(labels, bars, strict=True)]
    cats_l, cats_r = categories[:4], categories[4:]
    letters = ("E", "F")

    def draw(ax, cats, title, letter):
        for xi, (lab, bars) in enumerate(cats):
            col = GREY_BAR
            n = len(bars)
            w = 0.8 / n
            for k, (v, half) in enumerate(bars):
                x = xi - 0.4 + w * (k + 0.5)
                ax.bar([x], [v - lo], width=w * 0.92, bottom=lo, color=col,
                       alpha=0.35 if (n > 1 and k == 0) else 0.85, zorder=3,
                       yerr=([[half], [half]] if half else None),
                       error_kw=dict(ecolor="#222222", elinewidth=0.9, capsize=2.5,
                                     capthick=0.9, zorder=4))
                ax.text(x, (lo + v) / 2, f"{v:.3f}", ha="center", va="center",
                        rotation=90, fontsize=7, zorder=5)
        ax.set_xticks(range(len(cats)), [c[0] for c in cats], fontsize=8)
        ax.tick_params(axis="x", labelrotation=45)
        for t in ax.get_xticklabels():
            t.set_ha("right")
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_facecolor("white")
        ax.grid(False)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("black")
            ax.spines[side].set_linewidth(0.55)
        ticks = [t for t in np.arange(0.2, hi + 1e-9, 0.1)]
        ax.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
        for yt in ticks:
            ax.axhline(yt, color="#d4d4d4", linewidth=0.7, zorder=0)
        ax.tick_params(axis="both", which="major", direction="in", length=4, width=0.55,
                       labelsize=8, colors="black")
        ax.set_title(title, fontsize=8.5, pad=4, loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", pad=1)
        if letter:
            ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                        xytext=(-52, 12), textcoords="offset points",
                        fontsize=13, fontweight="bold", va="top", ha="left")

    with plt.rc_context({"savefig.facecolor": "white", "figure.facecolor": "white",
                         "axes.titleweight": "normal", "axes.labelcolor": "black",
                         "text.color": "black"}):
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(8.0, 2.1), dpi=200)
        draw(axl, cats_l, "Separate corpora", letters[0])
        draw(axr, cats_r, "Pooled", letters[1])
        axl.set_ylabel("Per-gene Spearman ρ", fontsize=7.5, fontweight="bold")
        fig.tight_layout()

        for ext in ("png", "pdf"):
            fig.savefig(output / f"Fig3EF.{ext}", bbox_inches="tight")
        plt.close(fig)


def plot_ranking(series, output):
    pub = series.loc["PUB", "PUB"]
    genes = ["TTR", "C3", "SOD1", "MAPT", "SCN9A", "HAO1", "APP", "TMPRSS6"]
    colours = ["#E24A33", "#348ABD", "#988ED5", "#777777", "#FBC15E", "#8EBA42",
               "#FFB5B8", "#4C566A"]
    fig = plt.figure(figsize=(11, 5.3), dpi=240, layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.05)
    with plt.style.context(["default", "ggplot"]):
        ax = fig.add_subplot(grid[0])
        bins = np.histogram_bin_edges(pub, bins=20)
        groups = pub.groupby(level="gene")
        active = [(g, c) for g, c in zip(genes, colours) if g in groups.groups]
        assert set(groups.groups) == {g for g, _ in active}
        ax.hist([groups.get_group(g) for g, _ in reversed(active)], bins=bins, stacked=True,
                color=[c for _, c in reversed(active)], label=[g for g, _ in reversed(active)],
                alpha=0.75, edgecolor="white", linewidth=0.35)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], title="Gene", loc="upper left", fontsize=7, ncol=2)
        ax.axvline(pub.mean(), color="red", linestyle="--", linewidth=1.5)
        ax.set_title("A   Publication-trained model", loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean Spearman ρ")
        ax.set_ylabel("Sequence pairs")
        ax.yaxis.get_major_locator().set_params(integer=True)
    comparison = fig.add_subplot(grid[1])
    draw_block_boxes(series, comparison)
    fig.savefig(output / "S12.png", bbox_inches="tight")
    plt.close(fig)


BOX = dict(facecolor=SURFACE, edgecolor="none", alpha=0.82, pad=2.0)


def draw_block_boxes(series, ax):
    arms = ("blend", "PUB", "CM", "_shuffled")
    rng = np.random.default_rng(3)
    y = np.arange(len(arms))[::-1]
    centres = y * 2.5
    for idx, corpus in enumerate(("CM", "PUB")):
        y = centres + (0.54 if idx == 0 else -0.54)
        data, pos, cols = [], [], []
        panel = series.loc[corpus]
        color = (ORANGE, BLUE)[idx]
        for yi, key in zip(y, arms):
            values = panel[key].values
            data.append(values)
            pos.append(yi)
            cols.append(color)
            ax.scatter(values, yi + rng.uniform(-0.18, 0.18, len(values)),
                       s=15, color=color, alpha=0.20,
                       edgecolor="none", zorder=2)
        bp = ax.boxplot(data, positions=pos, vert=False, widths=0.54, patch_artist=True,
                        showfliers=False, zorder=4,
                        medianprops=dict(color=INK, linewidth=2.2),
                        whiskerprops=dict(color=INK2, linewidth=1.2),
                        capprops=dict(color=INK2, linewidth=1.2))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.40)
            patch.set_edgecolor(INK2)
            patch.set_linewidth(1.0)
        genes = panel.groupby(level="gene")
        totals = genes.sum()
        counts = genes.size().to_numpy()
        draws = np.random.default_rng(20261213).integers(len(counts), size=(10000, len(counts)))
        denom = counts[draws].sum(axis=1)
        for yi, key in zip(y, arms):
            m = panel[key].mean()
            boot = totals[key].to_numpy()[draws].sum(axis=1) / denom
            lo, hi = np.quantile(boot, [0.025, 0.975])
            ax.plot([lo, hi], [yi, yi], color=INK, lw=3, marker="|", markersize=11,
                    markeredgewidth=2, zorder=5)
            ax.scatter([m], [yi], s=135, marker="D", color=INK, edgecolor=SURFACE,
                       linewidth=1.6, zorder=6)
            ax.text(m, yi + 0.34, f"{m:+.3f}", ha="center", va="bottom", fontsize=9.5,
                    fontweight="bold", color=INK, bbox=BOX, zorder=7)
        ax.axvline(0, color="#b9b8b3", linewidth=1.0, zorder=1)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.62, len(arms) - 0.30)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title("B   Within-block ranking on held-out genes",
                     loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean Spearman ρ")
    ax.set_yticks(centres, ["Pooled", "Publication", "CMsiRNAdb", "Shuffled"])
    ax.set_ylabel("Training corpus")
    ax.set_ylim(-1.2, centres.max() + 1.3)
    handles = [Patch(facecolor=c, alpha=0.6, label=l) for c, l in
               [(ORANGE, "CMsiRNAdb"), (BLUE, "Publication")]]
    ax.legend(handles=handles, ncol=2, frameon=False, loc="upper right",
              bbox_to_anchor=(1, 1.10), fontsize=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)
    path = Path(__file__).parent / "data" / "figure_data.json"
    data = json.loads(path.read_text())
    plot_intake(data["intake"], output)
    plot_transfer(data["transfer_mean_and_1.96sem"], output)
    series = pd.DataFrame(data["sequence_series"]).set_index(["corpus", "gene", "base"])
    plot_ranking(series, output)
