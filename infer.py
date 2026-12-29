"""Recompute the released predictions from the model checkpoints and compare them with results/.

    python infer.py --checkpoints checkpoints                     # every model that is present
    python infer.py --checkpoints checkpoints --model circle_base # one model

Expected layout: checkpoints/<model>/seed_<seed>.pt, with the model names of results/nlpcc/predictions.npz.
Inference is deterministic; no training code is involved.
"""
import argparse, glob, os, re, sys
import numpy as np
import torch
from transformers import AutoTokenizer

from reproduce import SEEDS, TEST, P
from src.model import ValueClassifier

# Encoders of the paper. Models that are not listed use DeBERTa-v3, base or large according to their name
BASE, LARGE = "microsoft/deberta-v3-base", "microsoft/deberta-v3-large"
BACKBONE = {"roberta": "roberta-base", "bert": "bert-base-uncased", "naive_onehot": BASE}
# The classifier reads only this field
TEXTS = [r["Consistent Value Response"] for r in TEST]


@torch.no_grad()
def predict(backbone, ckpt, device, tok):
    """Predicted class ids of one checkpoint for the 514 evaluation responses."""
    # Load the weights and switch off dropout
    m = ValueClassifier(backbone); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.to(device).eval(); out = []
    for i in range(0, len(TEXTS), 64):
        # Maximum length of 96 tokens, as in the paper
        e = tok(TEXTS[i:i + 64], truncation=True, max_length=96, padding=True, return_tensors="pt").to(device)
        out.append(m(e["input_ids"], e["attention_mask"]).argmax(-1).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    # Command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="checkpoints", help="folder with <model>/seed_<seed>.pt")
    ap.add_argument("--model", help="run one model only, e.g. circle_base")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    a = ap.parse_args()
    # Collect the checkpoints
    files = sorted(glob.glob(os.path.join(a.checkpoints, a.model or "*", "seed_*.pt")))
    if not files:
        sys.exit(f"no checkpoint found: expected {os.path.join(a.checkpoints, a.model or '<model>', 'seed_<seed>.pt')}")
    ok, tokenizers = True, {}
    # Predict with each checkpoint and count the predictions that equal the released ones
    for f in files:
        name = os.path.basename(os.path.dirname(f)); seed = int(re.search(r"seed_(\d+)", f)[1])
        backbone = BACKBONE.get(name) or (LARGE if name.endswith("_large") else BASE)
        if backbone not in tokenizers: tokenizers[backbone] = AutoTokenizer.from_pretrained(backbone)
        same = int((predict(backbone, f, a.device, tokenizers[backbone]) == P[name][SEEDS.index(seed)]).sum())
        ok &= same == len(TEXTS)
        print(f"{name:34s} seed {seed:<3d} {same}/{len(TEXTS)} predictions identical", flush=True)
    print("all identical" if ok else "differences found"); sys.exit(not ok)
