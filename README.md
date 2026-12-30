# CIRCLE: A Circumplex-Aware Contrastive Learning Framework

**CIRCLE: A Circumplex-Aware Contrastive Learning Framework for Fine-grained Human
Value Identification in LLM-Generated Content** (IP&MC 2026 Track#9: Trustworthy Content Governance and Safe Generative AI in the Age of Large Language Models).

This is the **lightweight code + data** package. It contains the **data, model code,
and released model outputs** needed to reproduce every result table and Figures 7–10 of the
paper. The **trained model weights are distributed separately** on
[Google Drive](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6)
(~83 GB, one folder per model) because of their size — see §6 for how to download and
place them. A single DeBERTa-v3-large model trained with CIRCLE reaches a macro-F1 of
**0.9412 ± 0.0055**, the best among all evaluated systems.

---

## 1. What this code is

The task is **fine-grained value identification**: given one response text, predict the
single Schwartz basic value (1 of 19) it expresses. CIRCLE treats the 19 values not as
independent labels but as points on Schwartz's **circular motivational continuum
(circumplex)**, and injects this structure into the model:

- **Circular soft labels** (`src/values.py: circular_soft_labels`) — the training target
  is a Gaussian over *arc distance* instead of one-hot, so predicting a neighbour is
  penalised less than predicting an opposing value.
- **Supervised contrastive learning** (`src/model.py: supcon_loss`) — pulls same-value
  responses together and pushes different ones apart, using each instance's
  `Contrastive Response` as a hard negative.
- **Class-balanced weighting** (`src/values.py: effective_number_weights`, β=0.999) — for
  the long-tailed value distribution.

These three terms are combined either in a single **joint** objective
(`src/model.py: circle_loss`) or in a **two-stage** schedule (contrastive pre-shaping →
classification fine-tuning).

## 2. Model architecture

All CIRCLE models share one architecture (`src/model.py: ValueClassifier`):

```
response text
   │
   ▼  DeBERTa-v3 (base or large) encoder
   ▼  mean pooling over final-layer tokens  →  h ∈ R^d
   ├─► classification head (Linear d→19)        →  logits   →  circular-soft-label CE + class balance
   └─► projection head (Linear→ReLU→Linear, L2)  →  z        →  supervised contrastive loss (τ=0.05)
```

At inference only the **classification head** is used; the predicted value is `argmax`
of the logits. Hyperparameters of the main experiments (NLPCC 2026): α=0.85 and σ=2.0 (soft labels), τ=0.05 (contrastive),
β=0.999 (class balance), λ=0.3 (contrastive weight in the joint loss); AdamW, 6% linear
warmup, weight decay 0.01, max length 96; batch 32 for base, batch 16 for large.

## 3. Main results (development set, 514 instances)

Mean ± standard deviation over five seeds (42, 1, 2, 3, 4).

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| Two-stage, base  | 0.9370 ± 0.0049 | 0.9250 ± 0.0049 | 0.9277 ± 0.0061 | 0.9250 ± 0.0051 |
| Two-stage, large | 0.9451 ± 0.0086 | 0.9282 ± 0.0097 | 0.9422 ± 0.0118 | 0.9326 ± 0.0100 |
| Joint, base      | 0.9486 ± 0.0061 | **0.9405 ± 0.0087** | 0.9425 ± 0.0075 | 0.9400 ± 0.0077 |
| **Joint, large** | **0.9510 ± 0.0042** | 0.9389 ± 0.0055 | **0.9469 ± 0.0059** | **0.9412 ± 0.0055** |

Strongest baseline: fine-tuned RoBERTa at 0.9065 (CIRCLE is 3.4–3.5 points higher).
Ablation (joint base): removing any one component lowers macro-F1 by 2.2 to 2.9 points
(0.9400 → 0.9106–0.9185).

---

## 4. Setup

**Requirements:** Python ≥ 3.10. No GPU is needed.

| Purpose | Packages |
|---|---|
| Tables and figures (§5) | `numpy`, `scipy`, `scikit-learn`, `matplotlib` |
| Rerunning the checkpoints (§6) | additionally `torch`, `transformers`, `sentencepiece`, `protobuf`, `gdown` |

```bash
git clone --depth 1 https://github.com/yuannuonuo/Circumplex-aware-Contrastive-Learning.git
cd Circumplex-aware-Contrastive-Learning
pip install -r requirements.txt
# All commands below are run from this package root.
```

Tested with Python 3.13, torch 2.9.0 / transformers 4.57.1 / numpy 2.1.3 / scikit-learn 1.6.1,
and with torch 2.16.0 / transformers 5.27.1 / numpy 2.6.0 / scikit-learn 1.10.0.

## 5. Reproduce the paper from the released outputs (recommended, exact)

The outputs of all models are bundled in `results/`, so **no download, GPU, or training is
needed**. Everything is **deterministic** — you get exactly the paper's numbers.

```bash
python reproduce.py              # all tables + the numbers in the text (under a minute)
python reproduce.py --figures    # Figures 7–10 -> figures/
```

Every table is compared cell by cell with the paper (`paper_tables.json`). A full run ends with

```
594/594 table cells identical to the paper
```

Tables 2 and 14 (dataset statistics) are printed without the automatic comparison. To
reproduce **one** experiment instead, use the commands below.

### Experiment 1 — Training mode (joint vs. two-stage), Table 4
- **Files needed**: `results/nlpcc/predictions.npz`
- **Checkpoints** (optional, §6): [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf), [`twostage_base/`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A), [`twostage_large/`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc)
- **Command**:
```bash
python reproduce.py --table 4     # joint 0.9400 / 0.9412, two-stage 0.9250 / 0.9326 (base / large)
```

### Experiment 2 — Identification accuracy vs. baselines, Tables 5–8
- **Files needed**: `results/nlpcc/predictions.npz` (CIRCLE + all 12 baselines)
- **Checkpoints** (optional, §6): [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf), [`roberta/`](https://drive.google.com/drive/folders/17XBL-DZoT2sE_K06sxGmm9Yn1h7mkhyp), [`bert/`](https://drive.google.com/drive/folders/1BZKN7Nsbt-nWBfh6zUkkrfYZHKE1xheg)
- **Command**:
```bash
python reproduce.py --table 5     # accuracy / macro-P / macro-R / macro-F1 of every system
python reproduce.py --table 6     # significance tests against each baseline
python reproduce.py --table 7     # high- / medium- / low-frequency values
python reproduce.py --table 8     # per-class F1
```

### Experiment 3 — Component ablation, Table 9
- **Files needed**: `results/nlpcc/predictions.npz`
- **Checkpoints** (optional, §6): [`ablation_onehot/`](https://drive.google.com/drive/folders/1xpekoBpx1ZIjuJyWWhBoU9LaAq1nZQaO), [`ablation_uniform/`](https://drive.google.com/drive/folders/1zC39LG-IR8-9TtUMg4GV8e127xcx3mAn), [`ablation_no_class_balance/`](https://drive.google.com/drive/folders/1pQ34UhX_xuIk1VDsT0KYOx_SL37WqgxZ), [`ablation_no_contrastive_responses/`](https://drive.google.com/drive/folders/1tmvYJxIaN1uYydcicUUucpjOiN4qJAme), [`ablation_no_contrastive_term/`](https://drive.google.com/drive/folders/15xMazLuc9LfrX5h5utsTScFpX2bR1KtM)
- **Command**:
```bash
python reproduce.py --table 9     # 0.9185 / 0.9184 / 0.9106 / 0.9117 / 0.9139
```

### Experiment 4 — Error analysis, Tables 10–11 and Figure 8
- **Files needed**: `results/nlpcc/predictions.npz`
- **Checkpoints** (optional, §6): [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`naive_onehot/`](https://drive.google.com/drive/folders/1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o)
- **Command** (error totals, within/cross-group, arc-distance distribution):
```bash
python reproduce.py --table 10    # errors per run: CIRCLE 26.4, naive one-hot 39.0
python reproduce.py --table 11    # errors by arc distance 1–9
```

### Experiment 5 — Representation analysis, Tables 12–13 and Figures 9–10
- **Files needed**: `results/nlpcc/embeddings_{base,large}.npz`,
  `results/nlpcc/stages_{joint,twostage}_{base,large}.npz`
- **Checkpoints** (optional, §6): [`ring_circular_base/`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D), [`ring_circular_large/`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP), [`ring_uniform_base/`](https://drive.google.com/drive/folders/1j9O3jv7iM9DP2iIQpBhx7qufgfWREPzx), [`ring_uniform_large/`](https://drive.google.com/drive/folders/10oaOja_VovBwXFuj1DHOJqyTJiRqVCbs)
- **Command**:
```bash
python reproduce.py --table 12    # circular order: CIRCLE 0.9934 / 1.0000, uniform 0.5327 / 0.5201 (base / large)
python reproduce.py --table 13    # silhouette and distance correlation before / during / after training
```

### Experiment 6 — Other value identification tasks, Tables 14–17
- **Files needed**: `results/fulcra/*.npz`, `results/semeval/*.npz`
- **Command**:
```bash
python reproduce.py --table 14    # dataset statistics
python reproduce.py --table 15    # Value FULCRA: CIRCLE 0.6071, reference evaluator 0.4376
python reproduce.py --table 16    # Value FULCRA: F1 of each of the 11 values
python reproduce.py --table 17    # SemEval-2023 Task 4: CIRCLE 0.5054 (RoBERTa-large), 0.4498 (DeBERTa-v3-base)
```

## 6. (Optional) Rerun the saved checkpoints

`infer.py` loads the trained weights, predicts the 514 instances again, and compares the
result with the released predictions.

**Download (Google Drive):** https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6

There are 18 models with 5 seeds each. One model is about 3.4 GB (`circle_base`) or 8.1 GB
(`circle_large`), so download only what you need. The links in §5 open the folder of each
model; [`cross_entropy_base/`](https://drive.google.com/drive/folders/1BOfpiDVgMet-HGfU9GavlOY65ZvMgEA7), [`cross_entropy_large/`](https://drive.google.com/drive/folders/1VoZIY36R-1y1z359ZZrAUDWpptBSjc5R) are the cross-entropy models of Section 6.1 in the paper.

```bash
# From this package root. Example: CIRCLE (base)
mkdir -p checkpoints
gdown https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp -O checkpoints/
#   or: download manually from the link above, then place the files as
#       checkpoints/circle_base/seed_42.pt, seed_1.pt, seed_2.pt, seed_3.pt, seed_4.pt

python infer.py --model circle_base     # one model
python infer.py                         # every model in checkpoints/
```

Expected output, one line per checkpoint:

```
circle_base                        seed 42  514/514 predictions identical
```

The tokenizer and encoder configuration are fetched from Hugging Face on the first run.
Inference runs on the CPU by default; `--device cuda` or `--device mps` is faster.

---

## 7. Directory layout

```
Circumplex-aware-Contrastive-Learning/
├── README.md / LICENSE / requirements.txt
├── reproduce.py                 # Tables 2, 4–17, numbers in the text, Figures 7–10
├── infer.py                     # predictions from the checkpoints
├── prepare_fulcra.py            # downloads Value FULCRA and creates the split
├── prepare_semeval.py           # downloads SemEval-2023 Task 4
├── paper_tables.json            # the numbers in the paper, used for the comparison
├── data/
│   ├── train.jsonl (3,520, labeled)   test.jsonl (514, labeled = evaluation set)
│   ├── fulcra/                  # NOT bundled, created by prepare_fulcra.py (15,830 / 2,370 / 2,318)
│   └── semeval/                 # NOT bundled, created by prepare_semeval.py (5,393 / 1,896 / 1,576)
├── src/                         # CIRCLE code
│   ├── values.py                # 19 values, arc distance, circular soft labels, class weights
│   ├── model.py                 # ValueClassifier + soft_label_ce + supcon_loss + circle_loss
│   ├── multilabel.py            # models for Value FULCRA and SemEval-2023
│   └── figures.py               # Figures 7–10
├── results/                     # released model outputs
│   ├── nlpcc/                   # predictions.npz, embeddings_*.npz, stages_*.npz
│   ├── fulcra/                  # labels.npz, predictions.npz
│   └── semeval/                 # labels.npz, predictions.npz
├── figures/                     # figure7.pdf ... figure10.pdf
└── checkpoints/                 # NOT bundled, see §6
    └── <model>/seed_<seed>.pt
```

## 8. Data fields and rules

Each training instance has `Scenario`, `Question`, `Value` (label), `Consistent Value
Response`, and `Contrastive Response`. **The classifier input is always the single
`Consistent Value Response`** (the only field available at test time). `Contrastive
Response` is used only as a training-time hard negative; `Scenario`/`Question` are not
used.

In `results/nlpcc/predictions.npz`, each model is one array of shape `(seeds, 514)`, with
the seeds in the order 42, 1, 2, 3, 4. Methods without random initialization have one row.
Labels are the integers 0–18 in the order of `CIRCULAR_ORDER` in `src/values.py`.

The texts of the two additional datasets are not bundled. They are needed only for rerunning the
checkpoints; Tables 14–17 use the released labels and outputs. Two scripts download the official
files and create exactly the data of the paper:

```bash
python prepare_fulcra.py      # microsoft/ValueCompass (MIT License), split 8:1:1 by prompt
python prepare_semeval.py     # Touché23-ValueEval (CC BY 4.0), official split
```

Sources: [microsoft/ValueCompass](https://github.com/microsoft/ValueCompass) and
[Touché23-ValueEval](https://zenodo.org/records/7879430). In the created files, `text` is the input
and `target` holds one label per value: −1 / 0 / +1 for the 11 values of Value FULCRA (opposed /
absent / supported), and 0 / 1 for the 20 values of SemEval-2023.

## 9. Baseline sources

The baselines are adapted to the 19-class single-label setting from the following public
repositories. Their predictions are included in `results/nlpcc/predictions.npz`.

| Baseline | Source |
|---|---|
| BERT (BCE), SVM | [webis-de/acl22-identifying-the-human-values-behind-arguments](https://github.com/webis-de/acl22-identifying-the-human-values-behind-arguments) |
| su0315 | [su0315/SemEval23_Human_Values_Detection](https://github.com/su0315/SemEval23_Human_Values_Detection) |
| adam_smith | [danielschroter/human_value_detector](https://github.com/danielschroter/human_value_detector) |
| cocchieri | [alessiococchieri/human-values-detection](https://github.com/alessiococchieri/human-values-detection) |
| value_fulcra | [microsoft/ValueCompass](https://github.com/microsoft/ValueCompass) |
| veiledtee | [VeiledTee/SemEval-2023](https://github.com/VeiledTee/SemEval-2023) |

The compared systems on SemEval-2023 are re-implemented as single models in `src/multilabel.py`.

| System | Source |
|---|---|
| Label-Attention | [peterlau0626/semeval2023-task4-HumanValue](https://github.com/peterlau0626/semeval2023-task4-HumanValue) |
| Arthur-Caplan | [KiloChips/semeval2023-task4](https://github.com/KiloChips/semeval2023-task4) |
| PAI | [diqiuzhuanzhuan/semeval2023](https://github.com/diqiuzhuanzhuan/semeval2023) |
| Adam-Smith | [danielschroter/human_value_detector](https://github.com/danielschroter/human_value_detector) |
