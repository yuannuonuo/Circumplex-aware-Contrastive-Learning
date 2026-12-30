"""Load the released weights into the models and run them on the evaluation data.

Weights are expected in checkpoints/<model>/seed_<seed>.pt (see README). Each function builds the model, loads the weights,
reads the texts, and returns the output of the model. Nothing is trained and nothing is read from saved predictions.
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoConfig, AutoTokenizer

from . import baselines as bl, multilabel as ml
from .model import ValueClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Folder of the weights and device of the inference; both can be changed on the command line of reproduce.py
CHECKPOINTS = os.path.join(ROOT, "checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# The five seeds of the paper
SEEDS = (42, 1, 2, 3, 4)

# Encoders of the NLPCC models. All others use DeBERTa-v3, base or large according to their name
BASE, LARGE = "microsoft/deberta-v3-base", "microsoft/deberta-v3-large"
BERT, ROBERTA = "bert-base-uncased", "roberta-base"
encoder_of = lambda name: {"roberta": ROBERTA, "bert": BERT}.get(name) or (LARGE if "_large" in name else BASE)

# Models of the two additional datasets: constructor and encoder
FULCRA = {"fulcra_circle": (lambda: ml.CircleMultiLabel(ml.DEBERTA, 11, 3), ml.DEBERTA), "fulcra_evaluator": (ml.Evaluator, ml.DEBERTA)}
SEMEVAL = {"semeval_circle_roberta_large": (lambda: ml.CircleMultiLabel(ml.ROBERTA, 20, 2), ml.ROBERTA),
           "semeval_circle_deberta_base": (lambda: ml.CircleMultiLabel(ml.DEBERTA, 20, 2), ml.DEBERTA),
           "semeval_label_attention": (ml.LabelAttention, ml.ROBERTA), "semeval_arthur_caplan": (ml.ArthurCaplan, ml.ROBERTA),
           "semeval_pai": (ml.PAI, ml.ROBERTA), "semeval_adam_smith": (ml.AdamSmith, ml.DEBERTA)}


def read_jsonl(*parts):
    """Rows of a file in data/. The files of the two additional datasets are created by the prepare scripts."""
    f = os.path.join(ROOT, "data", *parts)
    if not os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} is missing: run python prepare_{parts[0]}.py first")
    return [json.loads(l) for l in open(f, encoding="utf-8")]


# The classifier reads only the consistent response of the 514 evaluation instances
TEXTS = [r["Consistent Value Response"] for r in read_jsonl("test.jsonl")]


def checkpoint(model, file):
    """Path of one weight file; stops with a message if it has not been downloaded."""
    f = os.path.join(CHECKPOINTS, model, file)
    if not os.path.exists(f): sys.exit(f"{f} is missing: download the folder {model}/ from Google Drive (see README, section 5)")
    print(f"  loading {model}/{file}", file=sys.stderr, flush=True)
    return f


def load_weights(name, seed):
    """Weights of one model and seed."""
    state = torch.load(checkpoint(name, f"seed_{seed}.pt"), map_location="cpu")
    return state.get("model", state)


@torch.no_grad()
def run(forward, tokenizer, texts, max_length=96, batch=64, by_length=True):
    """Apply forward(ids, mask) to all texts. If by_length is true, texts of similar length share a batch, which is faster."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])) if by_length else range(len(texts))
    out = [None] * len(texts)
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        e = tokenizer([texts[j] for j in ids], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(DEVICE)
        for j, o in zip(ids, forward(e["input_ids"], e["attention_mask"]).float().cpu().numpy()): out[j] = o
    return np.stack(out)


# ---------------------------------------------------------------- NLPCC: CIRCLE, its variants, RoBERTa and BERT
def classify(name, seed):
    """Class ids and representations h of the 514 responses for a model with the architecture of CIRCLE."""
    encoder = encoder_of(name); model = ValueClassifier(encoder); model.load_state_dict(load_weights(name, seed)); model.to(DEVICE).eval()
    # The classification head is applied to the mean of the token states; keep both in one array
    both = lambda ids, mask: (lambda h: torch.cat([model.classifier(h), h], 1))(model.encode(ids, mask))
    out = run(both, AutoTokenizer.from_pretrained(encoder), TEXTS); k = model.classifier.out_features
    return out[:, :k].argmax(1), out[:, k:]


def pretrained(encoder):
    """Mean-pooled representations of the 514 responses from an encoder that has not been fine-tuned."""
    model = AutoModel.from_pretrained(encoder).float().to(DEVICE).eval()
    return run(lambda ids, mask: ml.mean_pool(model(input_ids=ids, attention_mask=mask).last_hidden_state, mask), AutoTokenizer.from_pretrained(encoder), TEXTS)


# ---------------------------------------------------------------- NLPCC: other baselines
def baseline(name, seed):
    """Class ids of the 514 responses for a value-detection system with an encoder."""
    state = load_weights(name, seed)
    if name == "value_fulcra":
        # Encoder trained on Value FULCRA, followed by logistic regression
        model = AutoModel.from_config(AutoConfig.from_pretrained(BERT)); model.load_state_dict(state["encoder"]); model.to(DEVICE).eval()
        h = run(lambda ids, mask: ml.mean_pool(model(input_ids=ids, attention_mask=mask).last_hidden_state, mask), AutoTokenizer.from_pretrained(BERT), TEXTS)
        return (h @ state["coef"].numpy().T + state["intercept"].numpy()).argmax(1)
    if name == "bert_bce":
        encoder = BERT; model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(BERT, num_labels=19))
        forward = lambda ids, mask: model(input_ids=ids, attention_mask=mask).logits
    else:
        build, encoder = {"su0315": (bl.Su0315, BERT), "adam_smith": (lambda: ml.AdamSmith(19), BASE), "cocchieri": (bl.Cocchieri, ROBERTA)}[name]
        model = forward = build()
    model.load_state_dict(state); model.to(DEVICE).eval()
    # su0315 does not mask the padding, so its output depends on the batch: keep the order of the file and its batch size
    options = dict(batch=32, by_length=False, max_length=512) if name == "su0315" else {}
    return run(forward, AutoTokenizer.from_pretrained(encoder), TEXTS, **options).argmax(1)


def classical(name):
    """Class ids of the 514 responses for a method without random initialization (files in checkpoints/classical/)."""
    import joblib
    load = lambda f: joblib.load(checkpoint("classical", f + ".joblib"))
    if name == "svm_kiesel": return load("svm_kiesel").predict(load("svm_kiesel_vectorizer").transform(TEXTS))
    # veiledtee: representations of the pretrained BERT; the others: TF-IDF of words and word pairs
    x = pretrained(BERT) if name == "veiledtee" else load("tfidf_vectorizer").transform(TEXTS)
    if name in ("veiledtee", "tfidf_xgboost"):
        from xgboost import XGBClassifier
        model = XGBClassifier(); model.load_model(checkpoint("classical", name + ".json")); return model.predict(x)
    return load(name).predict(x)


CLASSICAL = ("tfidf_linearsvc", "tfidf_logreg", "tfidf_xgboost", "svm_kiesel", "veiledtee")
SYSTEMS = ("bert_bce", "su0315", "adam_smith", "cocchieri", "value_fulcra")


# ---------------------------------------------------------------- other datasets
def predict_fulcra(name, seed):
    """States (-1, 0, +1) of the 11 values for the 2,318 test dialogues of Value FULCRA."""
    texts = [r["text"] for r in read_jsonl("fulcra", "test.jsonl")]
    build, encoder = FULCRA[name]; model = build(); tokenizer = AutoTokenizer.from_pretrained(encoder); state = load_weights(name, seed)
    if name == "fulcra_evaluator":
        # One prompt per dialogue and value; classes 0, 1, 2 stand for -1, 0, +1
        model.model.load_state_dict(state); model.to(DEVICE).eval()
        prompts = [ml.evaluator_prompt(t, v) for t in texts for v in ml.DEFINITIONS]
        return run(model, tokenizer, prompts, 512, 32).argmax(-1).reshape(len(texts), -1) - 1
    # All values at once; classes 0, 1, 2 stand for 0, +1, -1
    model.load_state_dict(state); model.to(DEVICE).eval()
    return np.array([0, 1, -1])[run(model, tokenizer, texts, 384).argmax(-1)]


def predict_semeval(name, seed):
    """Presence (0 or 1) of the 20 values for the 1,576 test arguments of SemEval-2023 Task 4."""
    texts = [r["text"] for r in read_jsonl("semeval", "test.jsonl")]
    build, encoder = SEMEVAL[name]; model = build(); model.load_state_dict(load_weights(name, seed)); model.to(DEVICE).eval()
    # The attention of Arthur-Caplan also covers the padding, so its output depends on the batch: keep the order of the file
    out = run(model, AutoTokenizer.from_pretrained(encoder), texts, 192, by_length=name != "semeval_arthur_caplan")
    # CIRCLE has two states per value; the other systems have one logit, present if the probability exceeds 0.5
    return out.argmax(-1) if out.ndim == 3 else (out > 0).astype(int)


# ---------------------------------------------------------------- access by name
class Predictions(dict):
    """Predictions of a model for all its seeds. A model is loaded and run the first time a table asks for it."""

    def __init__(self):
        """Start empty; representations of the NLPCC models are kept next to the predictions."""
        super().__init__(); self.h = {}

    def __missing__(self, name):
        """Run the inference of one model: array of shape (seeds, instances) or (seeds, instances, values)."""
        print(f"inference: {name} ({DEVICE})", file=sys.stderr, flush=True)
        if name in CLASSICAL: self[name] = classical(name).astype(int)[None]
        elif name in SYSTEMS: self[name] = np.stack([baseline(name, s) for s in SEEDS])
        elif name in FULCRA: self[name] = np.stack([predict_fulcra(name, s) for s in SEEDS])
        elif name in SEMEVAL: self[name] = np.stack([predict_semeval(name, s) for s in SEEDS])
        else:
            y, h = zip(*(classify(name, s) for s in SEEDS)); self[name] = np.stack(y); self.h[name] = np.stack(h)
        return self[name]

    def representations(self, name, seed=None):
        """Representations h of an NLPCC model: all seeds, or one seed. The name 'pretrained_<size>' gives the encoder before training."""
        if seed is not None and name not in self.h: return classify(name, seed)[1]    # one run is enough
        if name not in self.h:
            if name.startswith("pretrained_"): self.h[name] = pretrained(encoder_of(name))[None]
            elif name.endswith("_stage1"): self.h[name] = classify(name, 42)[1][None]    # released for seed 42 only
            else: self[name]
        return self.h[name] if seed is None else self.h[name][SEEDS.index(seed)]


P = Predictions()
