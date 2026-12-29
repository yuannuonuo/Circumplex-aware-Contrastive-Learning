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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from model import ValueClassifier
from reproduce import SEEDS, TEST, P, path

BASE, LARGE = "microsoft/deberta-v3-base", "microsoft/deberta-v3-large"
BACKBONE = {"roberta": "roberta-base", "bert": "bert-base-uncased", "naive_onehot": BASE}
TEXTS = [r["Consistent Value Response"] for r in TEST]


@torch.no_grad()
def predict(backbone, ckpt, device, tok):
    m = ValueClassifier(backbone); m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.to(device).eval(); out = []
    for i in range(0, len(TEXTS), 64):
        e = tok(TEXTS[i:i + 64], truncation=True, max_length=96, padding=True, return_tensors="pt").to(device)
        out.append(m(e["input_ids"], e["attention_mask"]).argmax(-1).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoints", default="checkpoints"); ap.add_argument("--model"); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
    ok = True
    for d in sorted(glob.glob(os.path.join(a.checkpoints, a.model or "*"))):
        n = os.path.basename(d); b = BACKBONE.get(n) or (LARGE if n.endswith("_large") else BASE); tok = AutoTokenizer.from_pretrained(b)
        for f in sorted(glob.glob(d + "/seed_*.pt")):
            s = int(re.search(r"seed_(\d+)", f)[1]); same = (predict(b, f, a.device, tok) == P[n][SEEDS.index(s)]).sum()
            ok &= same == len(TEXTS); print(f"{n:38s} seed {s:<3d} {same}/{len(TEXTS)} predictions identical", flush=True)
    print("all identical" if ok else "differences found"); sys.exit(not ok)
