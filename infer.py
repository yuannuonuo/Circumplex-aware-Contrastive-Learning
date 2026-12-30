"""Recompute the released predictions from the model checkpoints and compare them with results/.

    python infer.py                                  # every model in checkpoints/
    python infer.py --model circle_base              # one model
    python infer.py --model 'semeval_*' --device mps # a group of models on a GPU

Expected layout: checkpoints/<model>/seed_<seed>.pt. Models of the two additional datasets start with fulcra_ or semeval_;
all others belong to the NLPCC dataset. No training code is involved.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import torch
from transformers import AutoTokenizer

from reproduce import SEEDS, TEST, P, path
from src import multilabel as ml
from src.model import ValueClassifier

# NLPCC encoders. Models that are not listed use DeBERTa-v3, base or large according to their name
BASE, LARGE = "microsoft/deberta-v3-base", "microsoft/deberta-v3-large"
BACKBONE = {"roberta": "roberta-base", "bert": "bert-base-uncased", "naive_onehot": BASE}
# Additional datasets: model, encoder, name of the predictions in results/
FULCRA = {"fulcra_circle": (lambda: ml.CircleMultiLabel(ml.DEBERTA, 11, 3), ml.DEBERTA, "circle"),
          "fulcra_evaluator": (ml.Evaluator, ml.DEBERTA, "evaluator")}
SEMEVAL = {"semeval_circle_roberta_large": (lambda: ml.CircleMultiLabel(ml.ROBERTA, 20, 2), ml.ROBERTA, "circle_roberta_large"),
           "semeval_circle_deberta_base": (lambda: ml.CircleMultiLabel(ml.DEBERTA, 20, 2), ml.DEBERTA, "circle_deberta_base"),
           "semeval_label_attention": (ml.LabelAttention, ml.ROBERTA, "label_attention"),
           "semeval_arthur_caplan": (ml.ArthurCaplan, ml.ROBERTA, "arthur_caplan"),
           "semeval_pai": (ml.PAI, ml.ROBERTA, "pai"),
           "semeval_adam_smith": (ml.AdamSmith, ml.DEBERTA, "adam_smith")}


@torch.no_grad()
def run(model, tokenizer, texts, max_length, device, batch=64, by_length=True):
    """Model outputs for all texts. If by_length is true, texts of similar length share a batch, which is faster."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])) if by_length else range(len(texts))
    model.to(device).eval(); out = [None] * len(texts)
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        e = tokenizer([texts[j] for j in ids], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
        for j, o in zip(ids, model(e["input_ids"], e["attention_mask"]).float().cpu().numpy()): out[j] = o
    return np.stack(out)


def predict_nlpcc(name, state, device):
    """Class ids of the 514 responses. The classifier reads only the consistent response, at most 96 tokens."""
    encoder = BACKBONE.get(name) or (LARGE if name.endswith("_large") else BASE)
    model = ValueClassifier(encoder); model.load_state_dict(state)
    texts = [r["Consistent Value Response"] for r in TEST]
    return run(model, AutoTokenizer.from_pretrained(encoder), texts, 96, device).argmax(-1)


def predict_fulcra(name, state, device):
    """States (-1, 0, +1) of the 11 values for the 2,318 test dialogues."""
    if not os.path.exists(path("data/fulcra/test.jsonl")): sys.exit("data/fulcra/ is missing: run python prepare_fulcra.py first")
    build, encoder, _ = FULCRA[name]; model = build(); tokenizer = AutoTokenizer.from_pretrained(encoder)
    texts = [json.loads(l)["text"] for l in open(path("data/fulcra/test.jsonl"), encoding="utf-8")]
    if name == "fulcra_evaluator":
        # One prompt per dialogue and value; classes 0, 1, 2 stand for -1, 0, +1
        model.model.load_state_dict(state)
        prompts = [ml.evaluator_prompt(t, v) for t in texts for v in ml.DEFINITIONS]
        return run(model, tokenizer, prompts, 512, device, 32).argmax(-1).reshape(len(texts), -1) - 1
    # All values at once; classes 0, 1, 2 stand for 0, +1, -1
    model.load_state_dict(state)
    return np.array([0, 1, -1])[run(model, tokenizer, texts, 384, device).argmax(-1)]


def predict_semeval(name, state, device):
    """Presence (0 or 1) of the 20 values for the 1,576 test arguments."""
    if not os.path.exists(path("data/semeval/test.jsonl")): sys.exit("data/semeval/ is missing: run python prepare_semeval.py first")
    build, encoder, _ = SEMEVAL[name]; model = build(); model.load_state_dict(state)
    texts = [json.loads(l)["text"] for l in open(path("data/semeval/test.jsonl"), encoding="utf-8")]
    # The attention of Arthur-Caplan also covers the padding, so its output depends on the batch: keep the order of the file
    out = run(model, AutoTokenizer.from_pretrained(encoder), texts, 192, device, by_length=name != "semeval_arthur_caplan")
    # CIRCLE has two states per value; the other systems have one logit, present if the probability exceeds 0.5
    return out.argmax(-1) if out.ndim == 3 else (out > 0).astype(int)


def released(name, seed):
    """Released predictions of one model and seed."""
    i = SEEDS.index(seed)
    if name in FULCRA: return np.load(path("results/fulcra/predictions.npz"))[FULCRA[name][2]][i]
    if name in SEMEVAL: return np.load(path("results/semeval/predictions.npz"))[SEMEVAL[name][2]][i]
    return P[name][i]


if __name__ == "__main__":
    # Command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="checkpoints", help="folder with <model>/seed_<seed>.pt")
    ap.add_argument("--model", default="*", help="model name or pattern, e.g. circle_base")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    a = ap.parse_args()
    # Collect the checkpoints
    files = sorted(glob.glob(os.path.join(a.checkpoints, a.model, "seed_*.pt")))
    if not files:
        sys.exit(f"no checkpoint found: expected {os.path.join(a.checkpoints, a.model, 'seed_<seed>.pt')}")
    ok = True
    # Predict with each checkpoint and count the predictions that equal the released ones
    for f in files:
        name = os.path.basename(os.path.dirname(f)); seed = int(re.search(r"seed_(\d+)", f)[1])
        state = torch.load(f, map_location="cpu"); state = state.get("model", state)
        predict = predict_fulcra if name in FULCRA else predict_semeval if name in SEMEVAL else predict_nlpcc
        old, new = released(name, seed), predict(name, state, a.device)
        same = int((old == new).sum()); ok &= same == old.size
        print(f"{name:34s} seed {seed:<3d} {same}/{old.size} predictions identical", flush=True)
    print("all identical" if ok else "differences found"); sys.exit(not ok)
