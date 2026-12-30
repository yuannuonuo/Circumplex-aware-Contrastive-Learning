"""Data-driven figures of the paper: 7 (label distribution), 8 (errors on the circle), 9 and 10 (t-SNE)."""
import json, os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Wedge
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from .values import CIRCULAR_ORDER as V, HIGHER_ORDER, ID2GROUP, LABEL2ID, NUM_CLASSES as K, effective_number_weights

# Paths, labels, and the color of each higher-order dimension
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = lambda *p: os.path.join(ROOT, *p)
labels = lambda f: np.array([LABEL2ID[json.loads(l)["Value"]] for l in open(path("data", f), encoding="utf-8")])
GROUPS = list(HIGHER_ORDER); COLORS = dict(zip(GROUPS, ("#378ADD", "#D85A30", "#1D9E75", "#7F77DD")))
# Font settings of the paper
plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "axes.unicode_minus": False, "pdf.fonttype": 42})


def figure7(out):
    """Figure 7: training instances per value (bars) and class-balanced weights (line)."""
    # Class counts, order by frequency, and class weights (beta = 0.999)
    n = np.bincount(labels("train.jsonl"), minlength=K); o = sorted(range(K), key=lambda k: -n[k]); w = effective_number_weights(n)
    fig, ax = plt.subplots(figsize=(11, 5)); ax.bar(range(K), n[o], color=[COLORS[ID2GROUP[k]] for k in o])
    # Left axis: counts. Right axis: weights, with a dashed line at the mean of 1
    ax.set_xticks(range(K), [V[k] for k in o], rotation=45, ha="right"); ax.set_ylabel("Training instances"); b = ax.twinx()
    b.plot(range(K), w[o], "o-", color="#c0392b", ms=4); b.axhline(1, ls="--", color="#c0392b", lw=.8); b.set_ylabel("Class weight"); b.set_ylim(0)
    ax.legend(handles=[Patch(color=c, label=g) for g, c in COLORS.items()], loc="upper center", ncol=4, frameon=False)
    fig.savefig(f"{out}/figure7.pdf", bbox_inches="tight"); plt.close(fig)


def figure8(out, P):
    """Figure 8: errors of the five runs on the value circle, for the naive one-hot model and CIRCLE."""
    # Positions of the values on the circle, clockwise from the top
    Y = labels("test.jsonl"); t = np.pi / 2 - 2 * np.pi * np.arange(K) / K; xy = np.c_[np.cos(t), np.sin(t)]
    # Arc distance, and the three shades for near, middle and opposing errors
    dist = lambda a, b: min(abs(a - b), K - abs(a - b)); fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.1)); C = ("#8fbce3", "#4a8fca", "#123f7a"); start = 0
    # Colored ring that marks the four higher-order dimensions
    light = ("#d6e6f7", "#f8e0cc", "#dcecd5", "#e6dcf0"); spans = []
    for g in GROUPS: spans.append((start, start + len(HIGHER_ORDER[g]) - 1)); start += len(HIGHER_ORDER[g])
    for ax, k, title in zip(axes, ("naive_onehot", "circle_base"), ("(a) Naive one-hot model", "(b) CIRCLE")):
        # Count each pair (true value, predicted value) over the five runs
        N = Counter((int(y), int(q)) for p in P[k] for y, q in zip(Y, p) if y != q); h = 180 / K
        for (i, j), c in zip(spans, light): ax.add_patch(Wedge((0, 0), 1.13, 90 - 360 * j / K - h, 90 - 360 * i / K + h, width=.13, color=c, lw=0))
        # One arrow per pair, thicker if the error is more frequent; far errors are drawn last
        for (y, q), n in sorted(N.items(), key=lambda e: dist(*e[0])):
            d = dist(y, q); c = 0 if d <= 2 else 1 if d <= 6 else 2; s = 1 if (q - y) % K <= K // 2 else -1
            r = s * (.45 if d == 1 else .34 if d == 2 else .22 if d <= 6 else .06)
            ax.add_patch(FancyArrowPatch(xy[y], xy[q], connectionstyle=f"arc3,rad={r}", arrowstyle="-|>,head_length=4,head_width=2", shrinkA=4, shrinkB=4, lw=.7 + 1.5 * n / 5, color=C[c], zorder=2 + c, joinstyle="miter"))
        # Points and names of the values
        ax.scatter(*xy.T, s=26, c="#333333", zorder=9)
        for i, (x, y) in enumerate(xy):
            ax.text(1.2 * x, 1.2 * y, V[i].replace("–", "–\n") if i in (5, 6, 12, 13, 14, 15) else V[i], linespacing=.95, fontsize=12.5,
                    ha="center" if abs(x) < .1 else "left" if x > 0 else "right", va="bottom" if y > .95 else "top" if y < -.95 else "center")
        # Title with the errors per run
        far = sum(n for e, n in N.items() if dist(*e) >= 7) / 5
        ax.set_title(f"{title}\n{sum(N.values()) / 5:.1f} errors per run, {far:.1f} opposing", fontsize=13, pad=10); ax.set(xlim=(-1.95, 1.95), ylim=(-1.4, 1.4), aspect="equal"); ax.axis("off")
    # Legends for the arc distance and the higher-order dimensions
    fig.legend(handles=[Line2D([], [], color=c, lw=3, label=l) for c, l in zip(C, ("Arc distance 1–2 (near)", "Arc distance 3–6", "Arc distance ≥ 7 (opposing)"))], loc="lower center", bbox_to_anchor=(.5, .055), ncol=3, frameon=False, fontsize=13)
    fig.legend(handles=[Patch(color=c, label=g.replace("-", " ") if g[0] == "O" else g) for g, c in zip(GROUPS, light)], loc="lower center", bbox_to_anchor=(.5, -.005), ncol=4, frameon=False, fontsize=13)
    fig.subplots_adjust(left=0, right=1, top=.89, bottom=.13, wspace=0); fig.savefig(f"{out}/figure8.pdf", bbox_inches="tight", pad_inches=.05); plt.close(fig)


def _rotation(A, B):
    """Orthogonal matrix that best aligns A with B (no scaling)."""
    U, _, W = np.linalg.svd(A.T @ B); return U @ W


def figure_tsne(out, name, kind, titles, stages):
    """Figures 9 and 10: t-SNE of the 514 responses before training, after Stage 1 (two-stage training only), and after training, colored by value and by higher-order dimension."""
    # Ideal positions on the circle, used only to rotate the maps
    Y = labels("test.jsonl"); center = lambda a: a - a.mean(0); t = 2 * np.pi * Y / K + np.pi / 2; ring = center(np.c_[np.cos(t), np.sin(t)])
    fig, axes = plt.subplots(4, len(titles), figsize=(5 * len(titles), 19.3)); tab = plt.get_cmap("tab20")
    for r, b in enumerate(("base", "large")):
        # Representations before training, after Stage 1 (two-stage training only), and after training
        E = [e for e in stages(kind, b) if e is not None]
        # t-SNE maps with a fixed seed
        xy = [center(TSNE(n_components=2, init="pca", perplexity=30, random_state=42).fit_transform(e).astype(float)) for e in E]
        # Rotate all maps after the first one to the same orientation; distances do not change
        xy[-1] = xy[-1] @ _rotation(xy[-1], ring); xy[1:-1] = [m @ _rotation(m, xy[-1]) for m in xy[1:-1]]; lim = 1.08 * max(np.abs(m).max() for m in xy[1:])
        # Upper rows: colors of the 19 values. Lower rows: colors of the four dimensions
        for part, color in enumerate(([tab(y) for y in Y], [COLORS[ID2GROUP[y]] for y in Y])):
            for c in range(len(xy)):
                ax = axes[2 * part + r][c]; L = 1.08 * np.abs(xy[0]).max() if c == 0 else lim
                ax.scatter(*xy[c].T, s=9, c=color, alpha=.85, linewidths=0); ax.set(xticks=[], yticks=[], xlim=(-L, L), ylim=(-L, L))
                # The silhouette coefficient is computed on the original representations
                ax.text(.02, .97, f"silhouette={silhouette_score(E[c], Y, metric='cosine'):.2f}", transform=ax.transAxes, fontsize=15, va="top", bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=.75))
                if r == 0: ax.set_title(titles[c], fontsize=20)
                if c == 0: ax.set_ylabel(f"DeBERTa-v3-{b}", fontsize=19)
    plt.tight_layout(); dot = lambda c, l, s: Line2D([], [], marker="o", ls="", color=c, label=l, markersize=s)
    # Legends for the values and the dimensions
    fig.legend(handles=[dot(tab(k), V[k], 10) for k in range(K)], loc="center left", bbox_to_anchor=(.99, .75), fontsize=13, frameon=False)
    fig.legend(handles=[dot(c, g, 15) for g, c in COLORS.items()], loc="center left", bbox_to_anchor=(.99, .25), fontsize=19, frameon=False)
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight"); plt.close(fig)


def draw(number, out, P, stages):
    """Write one figure as a PDF file to the folder out. P holds the predictions; stages returns the representations during training."""
    if number == 7: figure7(out)
    if number == 8: figure8(out, P)
    if number == 9: figure_tsne(out, "figure9", "joint", ("Raw", "Final"), stages)
    if number == 10: figure_tsne(out, "figure10", "twostage", ("Raw", "After stage 1", "After stage 2"), stages)
