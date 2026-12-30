# CIRCLE: A Circumplex-Aware Contrastive Learning Framework

**CIRCLE: A Circumplex-Aware Contrastive Learning Framework for Fine-grained Human
Value Identification in LLM-Generated Content** (IP&MC 2026 Track#9: Trustworthy Content Governance and Safe Generative AI in the Age of Large Language Models).

This is the **lightweight code + data** package. It contains the **data and the model code**. The
**trained model weights are distributed separately** on
[Google Drive](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6)
(~150 GB, one folder per model) because of their size. The results of the paper are reproduced by
**loading these weights into the models and running inference on the evaluation data** — see §5 for
which weights to download and which command to run. A single DeBERTa-v3-large model trained with CIRCLE reaches a macro-F1 of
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

**Requirements:** Python ≥ 3.10.

```bash
git clone --depth 1 https://github.com/yuannuonuo/Circumplex-aware-Contrastive-Learning.git
cd Circumplex-aware-Contrastive-Learning
pip install -r requirements.txt
# All commands below are run from this package root.
```

The device (CUDA / Apple MPS / CPU) is auto-detected; `--device cpu` selects one by hand. The tokenizers and the
encoder configurations are fetched from Hugging Face on the first run.

## 5. Reproduce the paper from the released weights

Every experiment has the same three steps.

**Step 1 — Download the weights of the experiment.**
Google Drive: https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6

The experiments below list the folders they need, with a direct link to each folder. One folder
holds one model with five weight files, one per seed (`seed_42.pt`, `seed_1.pt`, `seed_2.pt`, `seed_3.pt`, `seed_4.pt`).

```bash
# Example: CIRCLE (base), 3.4 GB
mkdir -p checkpoints
gdown https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp -O checkpoints/
#   or: open the link in a browser, download the files, and place them by hand
```

**Step 2 — Place them** under `checkpoints/`, with the folder names of Google Drive:

```
checkpoints/
├── circle_base/
│   ├── seed_42.pt
│   ├── seed_1.pt
│   ├── seed_2.pt
│   ├── seed_3.pt
│   └── seed_4.pt
├── circle_large/
│   └── ...
└── classical/              # methods without random initialization: one file per method
```

**Step 3 — Run the command of the experiment.** `reproduce.py` loads the weights into the models
(`src/inference.py`), predicts the evaluation instances, and prints the table. If a weight file is missing, it names
the folder to download. Several tables can be given at once, e.g. `--table 5 6 7 8`; each model is then run only once.

### Experiment 1 — Training mode (joint vs. two-stage), Table 4
- **Weights to download** (place under `checkpoints/`):
  - Joint: [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf)
  - Two-stage: [`twostage_base/`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A), [`twostage_large/`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc)
- **Command**:
```bash
python reproduce.py --table 4     # joint 0.9400 / 0.9412, two-stage 0.9250 / 0.9326 (base / large)
```

### Experiment 2 — Identification accuracy vs. baselines, Tables 5–8
- **Weights to download** (place under `checkpoints/`):
  - CIRCLE: [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf)
  - TF-IDF methods, SVM, veiledtee: [`classical/`](https://drive.google.com/drive/folders/1f23cRW6f3qlyqoHdkGcvG7ineOcPSY92)
  - Fine-tuned encoders: [`roberta/`](https://drive.google.com/drive/folders/17XBL-DZoT2sE_K06sxGmm9Yn1h7mkhyp), [`bert/`](https://drive.google.com/drive/folders/1BZKN7Nsbt-nWBfh6zUkkrfYZHKE1xheg)
  - Value-detection systems: [`bert_bce/`](https://drive.google.com/drive/folders/1XVBUjjaZIvzWsnrKFDnxy6haPwUDDT1T), [`su0315/`](https://drive.google.com/drive/folders/1y0TOxvVj801o8H9i751Vyc8yT1Rw3DZ3), [`adam_smith/`](https://drive.google.com/drive/folders/1C5ipegRI-D1HayEKPS5UZ945_T4cwEe7), [`cocchieri/`](https://drive.google.com/drive/folders/1D0d33x8mfjWcTmkNpb8anKexF269VgY6), [`value_fulcra/`](https://drive.google.com/drive/folders/1BE6xVe-0lJ_8ARnKY3Y1DgYcAX1aovd0)
- **Command**:
```bash
python reproduce.py --table 5     # accuracy / macro-P / macro-R / macro-F1 of every system
python reproduce.py --table 6     # significance tests against each baseline
python reproduce.py --table 7     # high- / medium- / low-frequency values
python reproduce.py --table 8     # per-class F1
```
Tables 7 and 8 need only `circle_base/`, `circle_large/`, and `roberta/`.

### Experiment 3 — Component ablation, Table 9
- **Weights to download** (place under `checkpoints/`):
  - Complete model: [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp)
  - Variants: [`ablation_onehot/`](https://drive.google.com/drive/folders/1xpekoBpx1ZIjuJyWWhBoU9LaAq1nZQaO), [`ablation_uniform/`](https://drive.google.com/drive/folders/1zC39LG-IR8-9TtUMg4GV8e127xcx3mAn), [`ablation_no_class_balance/`](https://drive.google.com/drive/folders/1pQ34UhX_xuIk1VDsT0KYOx_SL37WqgxZ), [`ablation_no_contrastive_responses/`](https://drive.google.com/drive/folders/1tmvYJxIaN1uYydcicUUucpjOiN4qJAme), [`ablation_no_contrastive_term/`](https://drive.google.com/drive/folders/15xMazLuc9LfrX5h5utsTScFpX2bR1KtM)
- **Command**:
```bash
python reproduce.py --table 9     # complete 0.9400; variants 0.9185 / 0.9184 / 0.9106 / 0.9117 / 0.9139
```

### Experiment 4 — Error analysis, Tables 10–11 and Figure 8
- **Weights to download** (place under `checkpoints/`):
  - CIRCLE and the naive one-hot model: [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp), [`naive_onehot/`](https://drive.google.com/drive/folders/1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o)
- **Command**:
```bash
python reproduce.py --table 10    # errors per run: CIRCLE 26.4, naive one-hot 39.0
python reproduce.py --table 11    # errors by arc distance 1–9
python reproduce.py --figure 8    # errors on the value circle -> figures/figure8.pdf
```

### Experiment 5 — Representation analysis, Tables 12–13 and Figures 9–10
- **Weights to download** (place under `checkpoints/`):
  - Table 12: [`ring_circular_base/`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D), [`ring_uniform_base/`](https://drive.google.com/drive/folders/1j9O3jv7iM9DP2iIQpBhx7qufgfWREPzx), [`ring_no_contrastive_responses_base/`](https://drive.google.com/drive/folders/1yr3t9VvtvtxiTiQ2T87k1Wq3rhyBib0_), [`ring_circular_large/`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP), [`ring_uniform_large/`](https://drive.google.com/drive/folders/10oaOja_VovBwXFuj1DHOJqyTJiRqVCbs), [`ring_no_contrastive_responses_large/`](https://drive.google.com/drive/folders/19DOC0_NUgJQSy8QBvv9k_40I6cFi0K32)
  - Table 13: [`ring_circular_base/`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D), [`ring_circular_large/`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP), [`twostage_base/`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A), [`twostage_large/`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc), [`twostage_base_stage1/`](https://drive.google.com/drive/folders/17GeTCa8p3XiabUq9fLTep7BopcPfP7m7), [`twostage_large_stage1/`](https://drive.google.com/drive/folders/1B2gFTzyN6EKv-3AzMPNAqeGGVznokwAf)
- **Command**:
```bash
python reproduce.py --table 12    # circular order: CIRCLE 0.9934 / 1.0000, uniform 0.5327 / 0.5201 (base / large)
python reproduce.py --table 13    # distance correlation after training: joint 0.8513 / 0.9534, two-stage 0.8594 / 0.9141 (base / large)
python reproduce.py --figure 9 10 # t-SNE maps of joint and two-stage training
```
Table 13 and Figures 9–10 use one run, so one file per folder is enough: `seed_42.pt`, and `seed_1.pt` for `ring_circular_large/`.
`twostage_*_stage1/` holds the encoder after Stage 1. Joint training has no separate stages, so its `After Stage 1` cells are shown as `–`.

### Experiment 6 — Other value identification tasks, Tables 14–17
- **Weights to download** (place under `checkpoints/`):
  - Value FULCRA (Tables 15, 16): [`fulcra_circle/`](https://drive.google.com/drive/folders/1zXy9idHdAswbtCTx0ft6q7QY9AWVwp_k), [`fulcra_evaluator/`](https://drive.google.com/drive/folders/1Fd2E84c2IFOcUZoVFaHFtYkG5FJ4OeQ8)
  - SemEval-2023 Task 4 (Table 17): [`semeval_circle_roberta_large/`](https://drive.google.com/drive/folders/1GYW1XtgH9dP9fuk3q23lO8lmD_2qFVWX), [`semeval_circle_deberta_base/`](https://drive.google.com/drive/folders/1_P0KLy_aGEONtpBY-6UWs9Z-nDRmLiXl), [`semeval_label_attention/`](https://drive.google.com/drive/folders/1uCbDPVAb-JHhiU5jK2HrcjlykjmLbcGv), [`semeval_arthur_caplan/`](https://drive.google.com/drive/folders/1mbMQGrlLEm9GnotDqP-H-Giyfxa7wcTa), [`semeval_pai/`](https://drive.google.com/drive/folders/18WyGjDhihZ54SRSstJojKAZe8M6Baa4a), [`semeval_adam_smith/`](https://drive.google.com/drive/folders/1zJysZasgtMZ6omSED6qM8Twys2MwYfPV)
- **Command**:
```bash
python prepare_fulcra.py          # downloads Value FULCRA and creates the split (once)
python prepare_semeval.py         # downloads SemEval-2023 Task 4 (once)
python reproduce.py --table 14    # dataset statistics (no weights needed)
python reproduce.py --table 15    # Value FULCRA: CIRCLE 0.6071, reference evaluator 0.4376
python reproduce.py --table 16    # Value FULCRA: F1 of each of the 11 values
python reproduce.py --table 17    # SemEval-2023 Task 4: CIRCLE 0.5054 (RoBERTa-large), 0.4498 (DeBERTa-v3-base)
```

### Dataset statistics and numbers in the text
```bash
python reproduce.py --table 2     # length and class imbalance of the dataset (no weights needed)
python reproduce.py --figure 7    # class frequencies and class weights (no weights needed)
python reproduce.py --text        # numbers that appear only in the running text
```
`--text` needs [`cross_entropy_base/`](https://drive.google.com/drive/folders/1BOfpiDVgMet-HGfU9GavlOY65ZvMgEA7) and [`cross_entropy_large/`](https://drive.google.com/drive/folders/1VoZIY36R-1y1z359ZZrAUDWpptBSjc5R) (Section 6.1 of the paper), and `circle_*`, `roberta`,
`naive_onehot`, and `ring_*` from the experiments above.

---

## 6. Directory layout

```
Circumplex-aware-Contrastive-Learning/
├── README.md / LICENSE / requirements.txt
├── reproduce.py                 # tables and figures of the paper, by inference from the weights
├── prepare_fulcra.py            # downloads Value FULCRA and creates the split
├── prepare_semeval.py           # downloads SemEval-2023 Task 4
├── data/
│   ├── train.jsonl (3,520, labeled)   test.jsonl (514, labeled = evaluation set)
│   ├── fulcra/                  # NOT bundled, created by prepare_fulcra.py (15,830 / 2,370 / 2,318)
│   └── semeval/                 # NOT bundled, created by prepare_semeval.py (5,393 / 1,896 / 1,576)
├── src/                         # CIRCLE code
│   ├── values.py                # 19 values, arc distance, circular soft labels, class weights
│   ├── model.py                 # ValueClassifier + soft_label_ce + supcon_loss + circle_loss
│   ├── baselines.py             # su0315 and cocchieri
│   ├── multilabel.py            # models for Value FULCRA and SemEval-2023
│   ├── inference.py             # loads the weights into the models and runs them
│   └── figures.py               # Figures 7–10
└── checkpoints/                 # NOT bundled, download from Google Drive (§5)
    └── <model>/seed_<seed>.pt
```

## 7. Data fields and rules

Each training instance has `Scenario`, `Question`, `Value` (label), `Consistent Value
Response`, and `Contrastive Response`. **The classifier input is always the single
`Consistent Value Response`** (the only field available at test time). `Contrastive
Response` is used only as a training-time hard negative; `Scenario`/`Question` are not
used.

The texts of the two additional datasets are not bundled. The two `prepare_*.py` scripts download the official
files and create exactly the data of the paper:

- [microsoft/ValueCompass](https://github.com/microsoft/ValueCompass) (MIT License), split 8:1:1 by prompt
- [Touché23-ValueEval](https://zenodo.org/records/7879430) (CC BY 4.0), official split

In the created files, `text` is the input
and `target` holds one label per value: −1 / 0 / +1 for the 11 values of Value FULCRA (opposed /
absent / supported), and 0 / 1 for the 20 values of SemEval-2023.

## 8. Baseline sources

The baselines are adapted to the 19-class single-label setting from the following public
repositories. Their weights are on Google Drive (§5, Experiment 2).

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
