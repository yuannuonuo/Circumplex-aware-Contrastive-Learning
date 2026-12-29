"""Reproduce every result table and the data-driven figures of the paper from the released model outputs.

    python reproduce.py                 # all tables, checked cell by cell against the paper
    python reproduce.py --table 9       # one table
    python reproduce.py --figures       # Figures 7-10 -> figures/

No training and no GPU are needed. Inputs are in results/ (model outputs) and data/ (labels).
"""
import argparse, itertools, json, os
import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, silhouette_score
from src.values import CIRCULAR_ORDER, ID2GROUP, LABEL2ID, NUM_CLASSES as K, circular_distance_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = (42, 1, 2, 3, 4)
path = lambda *p: os.path.join(ROOT, *p)
read = lambda f: [json.loads(l) for l in open(path("data", f), encoding="utf-8")]
TRAIN, TEST = read("train.jsonl"), read("test.jsonl")
Y = np.array([LABEL2ID[r["Value"]] for r in TEST])
N_TRAIN = np.bincount([LABEL2ID[r["Value"]] for r in TRAIN], minlength=K)
BY_FREQ = sorted(range(K), key=lambda k: -N_TRAIN[k])
GROUPS = [("High-frequency", BY_FREQ[:6]), ("Medium-frequency", BY_FREQ[6:12]), ("Low-frequency", BY_FREQ[12:])]
RING = circular_distance_matrix()
P = dict(np.load(path("results/nlpcc/predictions.npz")))      # name -> (seeds, 514)

# ---------------------------------------------------------------- formatting
ms = lambda v, d=4: f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else f"{np.mean(v):.{d}f}"
diff = lambda x, d=4: f"{x:+.{d}f}" if abs(x) > 1e-12 else f"{0:.{d}f}"
stars = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
pval = lambda p, lo=1e-4: (f"<{lo:g}".replace("1e-04", "0.0001") if p < lo else f"{p:.4f}") + stars(p)

# ---------------------------------------------------------------- metrics and tests
prf = lambda p: precision_recall_fscore_support(Y, p, labels=range(K), zero_division=0)[:3]


def scores(name):
    """Per-seed accuracy, macro-P, macro-R, macro-F1."""
    R = [prf(p) for p in P[name]]
    return [accuracy_score(Y, p) for p in P[name]], *[[r[k].mean() for r in R] for k in range(3)]


def class_f1(name):
    return np.array([prf(p)[2] for p in P[name]])              # (seeds, 19)


def hits(name):
    """Correct predictions of each instance, on a common 0-5 scale."""
    return (P[name] == Y).sum(0) * (len(SEEDS) // len(P[name]))


def p_instance(a, b, mask=slice(None)):
    return wilcoxon(hits(a)[mask], hits(b)[mask]).pvalue


macro = lambda n: np.mean(scores(n)[3])


# ---------------------------------------------------------------- NLPCC tables
def table2():
    rows = []
    for name, f in (("Mean", np.mean), ("Std. deviation", np.std), ("Median", np.median), ("Minimum", np.min), ("Maximum", np.max)):
        rows.append([name] + [f"{f([len(r['Consistent Value Response'].split()) for r in D]):.2f}" for D in (TRAIN, TEST)])
    rows.append(["Mean length (chars)"] + [f"{np.mean([len(r['Consistent Value Response']) for r in D]):.1f}" for D in (TRAIN, TEST)])
    n = np.bincount(Y, minlength=K)
    rows += [["Instances", str(len(TRAIN)), str(len(TEST))], ["Most frequent", str(N_TRAIN.max()), str(n.max())], ["Least frequent", str(N_TRAIN.min()), str(n.min())],
             ["Imbalance ratio", f"{N_TRAIN.max() / N_TRAIN.min():.2f}", f"{n.max() / n.min():.2f}"]]
    return rows


def table4():
    out = []
    for b in ("base", "large"):
        j, t = f"circle_{b}", f"twostage_{b}"
        p = wilcoxon(class_f1(j).mean(0), class_f1(t).mean(0)).pvalue
        out.append([b.capitalize(), ms(scores(j)[3]), ms(scores(t)[3]), diff(macro(j) - macro(t)), pval(p)])
    return out


BASELINES = [("TF-IDF + LinearSVC", "tfidf_linearsvc"), ("TF-IDF + Logistic Regression", "tfidf_logreg"), ("TF-IDF + XGBoost", "tfidf_xgboost"),
             ("RoBERTa", "roberta"), ("BERT", "bert"), ("BERT (BCE)", "bert_bce"), ("SVM (Kiesel et al.)", "svm_kiesel"), ("su0315 (BERT)", "su0315"),
             ("adam_smith (DeBERTa)", "adam_smith"), ("cocchieri (RoBERTa)", "cocchieri"), ("value_fulcra (FULCRA)", "value_fulcra"), ("veiledtee (XGBoost)", "veiledtee")]


def table5():
    rows = [[n, *map(ms, scores(k))] for n, k in BASELINES + [("Joint (base)", "circle_base"), ("Joint (large)", "circle_large")]]
    for i, c in ((0, "Classical pipelines"), (3, "Fine-tuned encoders"), (5, "Value-detection systems"), (12, "CIRCLE (ours)")):
        rows[i].insert(0, c)
    return rows


def table6():
    return [[n] + [x for b in ("circle_base", "circle_large") for x in (diff(macro(b) - macro(k)), pval(p_instance(b, k)))] for n, k in BASELINES]


def table7():
    out = []
    for g, ids in GROUPS:
        f = lambda n: class_f1(n)[:, ids].mean(1)
        out.append([f"{g} ({len(ids)} values)", "RoBERTa", ms(f("roberta")), "–", "–"])
        for n, k in (("CIRCLE (base)", "circle_base"), ("CIRCLE (large)", "circle_large")):
            out.append([n, ms(f(k)), diff(f(k).mean() - f("roberta").mean()), pval(p_instance(k, "roberta", np.isin(Y, ids)))])
    return out


def table8():
    F = [class_f1(n) for n in ("roberta", "circle_base", "circle_large")]
    return [([g] if j == 0 else []) + [CIRCULAR_ORDER[k], str(N_TRAIN[k]), str((Y == k).sum())] + [ms(f[:, k]) for f in F]
            for g, ids in GROUPS for j, k in enumerate(ids)]


ABLATION = [("One-hot labels", "ablation_onehot"), ("Uniform label smoothing", "ablation_uniform"), ("No class balancing", "ablation_no_class_balance"),
            ("No contrastive responses", "ablation_no_contrastive_responses"), ("No contrastive term (lambda=0)", "ablation_no_contrastive_term")]


def table9():
    return [["CIRCLE (base)", *map(ms, scores("circle_base")), "–", "–"]] + \
           [[n, *map(ms, scores(k)), diff(macro(k) - macro("circle_base")), pval(p_instance("circle_base", k))] for n, k in ABLATION]


def errors(name):
    """Arc distance of every prediction (0 = correct) and whether it leaves the higher-order group."""
    g = np.array([ID2GROUP[k] for k in range(K)])
    return RING[P[name], Y], g[P[name]] != g[Y]


def table10():
    cols = []
    for n in ("circle_base", "naive_onehot"):
        d, x = errors(n)
        cols.append([d > 0, (d > 0) & ~x, (d > 0) & x, d >= 7, d])
    rows = [[n] + [ms(c.sum(1), 1) for c in C[:4]] + [ms([s[s > 0].mean() for s in C[4]])] for n, C in zip(("CIRCLE (base)", "Naive one-hot"), cols)]
    m = [[c.sum(1).mean() for c in C[:4]] + [np.mean([s[s > 0].mean() for s in C[4]])] for C in cols]
    rows.append(["Difference"] + [diff(a - b, 1) for a, b in zip(m[0][:4], m[1][:4])] + [diff(m[0][4] - m[1][4])])
    rows.append(["p (instance)"] + [pval(wilcoxon(a.astype(int).sum(0), b.astype(int).sum(0)).pvalue) for a, b in zip(*cols)])
    return rows


def table11():
    C = [np.array([[(s == k).sum() for k in range(1, 10)] for s in errors(n)[0]]) for n in ("circle_base", "naive_onehot")]
    return [[n] + [ms(c[:, k], 1) for k in range(9)] for n, c in zip(("CIRCLE (base)", "Naive one-hot"), C)] + \
           [["Difference"] + [diff(x, 1) for x in C[0].mean(0) - C[1].mean(0)]]


# ---------------------------------------------------------------- representation
IU = np.triu_indices(K, 1)
TRIPLES = np.array(list(itertools.combinations(range(K), 3)))


def cosine_distance(C):
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return 1 - C @ C.T


def centroids(E, center=True):
    C = np.stack([E[Y == k].mean(0) for k in range(K)])
    return C - C.mean(0) if center else C


def triple_order(t):
    a, b = ((t[TRIPLES[:, i]] - t[TRIPLES[:, 0]]) % (2 * np.pi) for i in (1, 2))
    c = (a < b).mean()
    return max(c, 1 - c)


def angles(C):
    U, S, _ = np.linalg.svd(C, full_matrices=False)
    return np.arctan2(U[:, 1] * S[1], U[:, 0] * S[0])


def ring_measures(E):
    C = centroids(E.astype(np.float64)); M = cosine_distance(C); near = M.copy(); np.fill_diagonal(near, np.inf)
    return triple_order(angles(C)), spearmanr(M[IU], RING[IU]).statistic, (RING[np.arange(K), near.argmin(1)] <= 1).mean()


def ring_permutation(E, n=5000):
    """Permutation p-values of order consistency and distance correlation (vectorized)."""
    rng = np.random.default_rng(0); C = centroids(E.astype(np.float64)); t = angles(C); q = np.argsort(rng.random((n, K)), 1)
    a, b = ((t[q][:, TRIPLES[:, i]] - t[q][:, TRIPLES[:, 0]]) % (2 * np.pi) for i in (1, 2)); c = (a < b).mean(1)
    R = np.zeros((K, K)); R[IU] = rankdata(cosine_distance(C)[IU]); R += R.T; ring = rankdata(RING[IU]); ring = ring - ring.mean()
    corr = lambda M: (M - M.mean(-1, keepdims=True)) @ ring              # monotone in the Spearman correlation: ranks have fixed variance
    return ((np.maximum(c, 1 - c) >= triple_order(t) - 1e-12).sum() + 1) / (n + 1), ((corr(R[q[:, IU[0]], q[:, IU[1]]]) >= corr(R[IU]) - 1e-6).sum() + 1) / (n + 1)


def table12():
    out = []
    for b in ("base", "large"):
        E = np.load(path(f"results/nlpcc/embeddings_{b}.npz"))
        for n, k, c in (("Pretrained encoder", "pretrained", ("–", "–")), ("Uniform smoothing", "uniform", ("no", "yes")),
                        ("CIRCLE without contr. responses", "no_contrastive_responses", ("yes", "no")), ("CIRCLE", "circle", ("yes", "yes"))):
            out.append(([b.capitalize()] if k == "pretrained" else []) + [n, *c] + [ms(v) for v in zip(*map(ring_measures, E[k]))])
    return out + [["Chance level", "≈ 0.5", "0", f"{2 / 18:.4f}"]]


def table13():
    out = []
    for n, k in (("Joint", "joint"), ("Two-stage", "twostage")):
        for b in ("base", "large"):
            z = np.load(path(f"results/nlpcc/stages_{k}_{b}.npz")); E = [z[s] for s in ("before", "middle", "after")]
            out.append([n, b.capitalize()] + [f"{silhouette_score(e, Y, metric='cosine'):.4f}" for e in E] + [f"{ring_measures(e)[1]:.4f}" for e in E])
    return out


# ---------------------------------------------------------------- other datasets
def table14():
    out = []
    for d in ("fulcra", "semeval"):
        z = np.load(path(f"results/{d}/labels.npz")); L = [z[s] for s in ("train", "dev", "test")]; A = L[0] != 0; n = A.sum(0)
        out.append([d, str(L[0].shape[1]), f"{A.sum(1).mean():.1f}", " / ".join(str(len(l)) for l in L), f"{n.max() / n.min():.0f}:1"])
    return out


def macro_scores(tp, pp, g):
    div = lambda a, b: np.divide(a, b, out=np.zeros(np.broadcast_shapes(a.shape, b.shape)), where=np.broadcast_to(b, a.shape) > 0)
    return np.stack([x.mean((2, 3)) for x in (div(tp, pp), div(tp, g), div(2 * tp, pp + g))], -1)


def table15(R=10000):
    z = np.load(path("results/fulcra/predictions.npz")); G, A, B = z["gold"], z["circle"], z["evaluator"]; states = (-1, 0, 1); rng = np.random.default_rng(0)
    g = np.stack([(G == k).sum(0) for k in states])[None, None].astype(float); sh = (-1, len(SEEDS), 3, G.shape[1])

    def counts(Q):
        f = lambda a: np.moveaxis(np.stack(a), 2, 0).reshape(len(G), -1).astype(np.float32)
        return f([[(p == k) & (G == k) for k in states] for p in Q]), f([[p == k for k in states] for p in Q])
    a, b = counts(A), counts(B); d = [y - x for x, y in zip(a, b)]
    S = lambda c, M=None, s=1: macro_scores(*[(x.sum(0) + (0 if M is None else s * (M @ e))).reshape(sh) for x, e in zip(c, d)], g)
    ma, mb = S(a)[0], S(b)[0]; obs = (ma - mb).mean(0); n = np.zeros(3)
    for _ in range(R // 500):                                  # paired randomization: swap the two methods instance by instance
        M = rng.integers(0, 2, (500, len(G))).astype(np.float32)
        n += (np.abs((S(a, M) - S(b, M, -1)).mean(1)) >= np.abs(obs) - 1e-9).sum(0)
    acc = [(Q == G).mean((1, 2)) for Q in (A, B)]; p = [wilcoxon((A == G).sum((0, 2)), (B == G).sum((0, 2))).pvalue, *((n + 1) / (R + 1))]
    return [["CIRCLE", ms(acc[0]), *[ms(c) for c in ma.T]], ["Value FULCRA evaluator", ms(acc[1]), *[ms(c) for c in mb.T]],
            ["Difference", diff(acc[0].mean() - acc[1].mean()), *map(diff, obs)], ["p (instance)", *[pval(x, 1e-3) for x in p]]]


def table16():
    z = np.load(path("results/semeval/predictions.npz")); G = z["gold"].astype(int)

    def ev(k):
        Q = z[k].astype(int); f = [np.mean(2 * (q * G).sum(0) / np.maximum(q.sum(0) + G.sum(0), 1)) for q in Q]
        d = Q.sum(2) + G.sum(1); return f, np.where(d > 0, 2 * (Q * G).sum(2) / np.maximum(d, 1), 1.0).mean(0)
    out = []
    for b, k, others in (("RoBERTa-large", "circle_roberta_large", (("Label-Attention", "label_attention"), ("Arthur-Caplan", "arthur_caplan"), ("PAI", "pai"))),
                         ("DeBERTa-v3-base", "circle_deberta_base", (("Adam-Smith (single model)", "adam_smith"),))):
        f, i = ev(k); out.append([b, "CIRCLE", ms(f), "–", "–"])
        for n, o in others:
            fo, io = ev(o); out.append([n, ms(fo), diff(np.mean(f) - np.mean(fo)), pval(wilcoxon(np.round(i - io, 9)).pvalue)])
    return out


def in_text():
    """Numbers that appear only in the running text."""
    near = lambda n: 100 * np.mean(np.concatenate([d[d > 0] <= 2 for d in errors(n)[0]]))
    rows = [["6.1 CIRCLE vs. cross-entropy, base", pval(p_instance("circle_base", "cross_entropy_base"))],
            ["6.1 CIRCLE vs. cross-entropy, large", pval(p_instance("circle_large", "cross_entropy_large"))],
            ["6.1 circular vs. uniform labels, base", pval(p_instance("ring_circular_base", "ring_uniform_base"))],
            ["6.1 circular vs. uniform labels, large", pval(p_instance("ring_circular_large", "ring_uniform_large"))],
            ["5.4.4 errors within two steps, naive / CIRCLE", f"{near('naive_onehot'):.0f}% / {near('circle_base'):.0f}%"],
            ["5.4.2 values on which CIRCLE beats RoBERTa, base / large", " / ".join(str((class_f1(n).mean(0) > class_f1("roberta").mean(0)).sum()) for n in ("circle_base", "circle_large"))]]
    ps = [x for b in ("base", "large") for k in ("circle", "no_contrastive_responses") for e in np.load(path(f"results/nlpcc/embeddings_{b}.npz"))[k] for x in ring_permutation(e)]
    return rows + [["5.4.5 largest permutation p of the CIRCLE models", f"{max(ps):.4f}"]]


TABLES = {2: table2, 4: table4, 5: table5, 6: table6, 7: table7, 8: table8, 9: table9, 10: table10, 11: table11, 12: table12, 13: table13, 14: table14, 15: table15, 16: table16}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", type=int, choices=sorted(TABLES)); ap.add_argument("--figures", action="store_true"); a = ap.parse_args()
    if a.figures:
        from src.figures import make_all
        make_all(path("figures")); raise SystemExit
    paper = {int(k): v for k, v in json.load(open(path("paper_tables.json"), encoding="utf-8")).items()}; total = bad = 0
    for t in [a.table] if a.table else sorted(TABLES):
        rows = TABLES[t](); print(f"\nTable {t}")
        for r in rows: print("  " + " | ".join(r))
        if t in paper:
            pairs = [(x, y) for r, q in itertools.zip_longest(rows, paper[t], fillvalue=[]) for x, y in itertools.zip_longest(r, q)]
            miss = [(x, y) for x, y in pairs if x != y]; total += len(pairs); bad += len(miss)
            print(f"  -> {len(pairs) - len(miss)}/{len(pairs)} cells identical to the paper" + "".join(f"\n     reproduced {x!r}, paper {y!r}" for x, y in miss))
    if not a.table:
        print("\nNumbers in the text")
        for r in in_text(): print("  " + " | ".join(r))
        print(f"\n{total - bad}/{total} table cells identical to the paper"); raise SystemExit(bool(bad))
