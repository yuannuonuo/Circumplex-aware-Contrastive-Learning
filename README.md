# CIRCLE: A Circumplex-Aware Contrastive Learning Framework

**CIRCLE: A Circumplex-Aware Contrastive Learning Framework for Fine-grained Human
Value Identification in LLM-Generated Content** (IP&MC 2026 Track#9: Trustworthy Content Governance and Safe Generative AI in the Age of Large Language Models).

This is the **lightweight code + data** package. It contains the **data and the model code**. The
**trained model weights are distributed separately** on
[Google Drive](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6)
(~150 GB, one folder per model) because of their size. The results of the paper are reproduced by
**loading these weights into the models and running inference on the evaluation data** — see §5 for
which weights to download, which command to run, and which output to expect. A single DeBERTa-v3-large model trained with CIRCLE reaches a macro-F1 of
**0.9412 ± 0.0055**, the best among all evaluated systems.

> **Hardware: Apple M4 Max.** All experiments of the paper were run on an **Apple M4 Max** chip (16-core CPU, 128 GB unified
> memory) with the PyTorch **MPS** backend. The expected outputs in §5 were also produced on this machine. No NVIDIA GPU is needed.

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

### 4.1 Environment

Python 3.10 or later is needed. All commands of this README are run from the root folder of the repository.

```bash
git clone --depth 1 https://github.com/yuannuonuo/Circumplex-aware-Contrastive-Learning.git
cd Circumplex-aware-Contrastive-Learning
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Device.** CUDA, Apple MPS, or CPU is detected automatically. `--device cpu` (or `cuda`, `mps`) selects one by hand.
- **Internet access.** Tokenizers and encoder configurations are fetched from Hugging Face on the first run. Tables 5, 6, 12, and 13
  and Figures 9–10 also fetch the pretrained encoders, because they include results of an encoder that is not fine-tuned.
- **Disk space.** Each experiment needs only its own folders; the sizes are listed in §5. All folders together take about 150 GB.

### 4.2 Hardware and software of the paper

| | |
|---|---|
| **Chip** | **Apple M4 Max**, 16-core CPU |
| **Memory** | 128 GB unified memory |
| **PyTorch device** | **MPS** (Apple GPU), selected automatically on Apple silicon |
| **Versions behind the expected outputs in §5** | Python 3.13.5, PyTorch 2.16.0, Transformers 5.27.1, scikit-learn 1.10.0, XGBoost 3.5.0, NumPy 2.6.0 |

The code also runs on CUDA and on CPU. The last digits can then differ slightly, because floating-point
operations are not identical across devices.

### 4.3 Check the installation (no weights needed)

```bash
python reproduce.py --table 2
```

This reads the bundled data and prints the dataset statistics:

```
Table 2
  Mean | 23.68 | 23.76
  Std. deviation | 5.70 | 5.77
  Median | 23.00 | 23.00
  Minimum | 11.00 | 12.00
  Maximum | 101.00 | 64.00
  Mean length (chars) | 161.2 | 162.2
  Instances | 3520 | 514
  Most frequent | 400 | 58
  Least frequent | 68 | 10
  Imbalance ratio | 5.88 | 5.80
```

Columns: training set, evaluation set. The first five rows are response lengths in words.

### 4.4 Data

**Source of the main dataset.** `data/train.jsonl` and `data/test.jsonl` are the official data of
**NLPCC 2026 Shared Task 2: Schwartz's Basic Human Values' Detection and Alignment with LLMs** (Track 1, Fine-grained Value Detection):

- Dataset on GitHub: [ctge5/SVDA](https://github.com/ctge5/SVDA) (CC BY 4.0)
- Official website: [NLPCC 2026 Shared Tasks](http://tcci.ccf.org.cn/conference/2026/shared-tasks/)

| File here | File in the official repository | Instances |
|---|---|---|
| `data/train.jsonl` | `data/train.jsonl` | 3,520 |
| `data/test.jsonl` (evaluation set) | `data/dev.jsonl` | 514 |

The content is unchanged; only the second file is renamed. We thank the organizers for providing the data.

**All data used in the paper**

| Data | Used for | How to get it |
|---|---|---|
| `data/train.jsonl`, `data/test.jsonl` | Tables 2–13, all figures | included in this repository, from [ctge5/SVDA](https://github.com/ctge5/SVDA) |
| `data/fulcra/` (Value FULCRA) | Tables 14–16 | `python prepare_fulcra.py` |
| `data/semeval/` (SemEval-2023 Task 4) | Tables 14, 17 | `python prepare_semeval.py` |

The two scripts download the official files and write the splits used in the paper. They are run once and should print:

```
train: 15830 dialogues        # prepare_fulcra.py
dev: 2370 dialogues
test: 2318 dialogues

train: 5393 arguments         # prepare_semeval.py
dev: 1896 arguments
test: 1576 arguments
```

---

## 5. Reproduce the paper from the released weights

Every result is obtained in the same way: **download the weights → place them in `checkpoints/` → run one command**.
The command loads the weights into the models, runs inference on the evaluation data, and computes the table from the predictions.

### 5.1 Which experiment gives which result

| Result in the paper | Experiment | Weights | Time on Apple M4 Max | Command |
|---|---|---|---|---|
| Table 2, Figure 7 (dataset) | §4.3, §5.6 | none | < 1 min | `--table 2 --figure 7` |
| Table 14 (other datasets) | §5.6 | none | < 1 min | `--table 14` |
| Table 4 | 1 | 4 folders, 23 GB | about 5 min | `--table 4` |
| Tables 5–8 | 2 | 10 folders, 28 GB | about 9 min | `--table 5 6 7 8` |
| Table 9 | 3 | 6 folders, 21 GB | about 5 min | `--table 9` |
| Tables 10–11, Figure 8 | 4 | 2 folders, 7 GB | about 2 min | `--table 10 11 --figure 8` |
| Table 12 | 5 | 6 folders, 35 GB | about 9 min | `--table 12` |
| Table 13, Figures 9–10 | 6 | 6 folders, 25 GB | about 3 min | `--table 13 --figure 9 10` |
| Tables 15–16 | 7 | 2 folders, 7 GB | longest (see Experiment 7) | `--table 15 16` |
| Table 17 | 8 | 6 folders, 34 GB | about 16 min | `--table 17` |
| Numbers in the running text | §5.6 | see §5.6 | about 8 min | `--text` |

Each command is `python reproduce.py` followed by the options in the last column. Folders shared by several experiments are downloaded only once.
The times cover inference with all weights of the experiment, without the download. They were measured while several experiments
ran in parallel, so a single experiment is usually faster.

### 5.2 Download and place the weights

All weights are in one [Google Drive folder](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6), with one subfolder per model.
There are two ways to download a subfolder.

**Option A — command line.** Define this helper once in the terminal. Each experiment below lists the `get` lines it needs.

```bash
mkdir -p checkpoints
get() { gdown --continue "https://drive.google.com/drive/folders/$1" -O checkpoints/; }
```

The files are saved to `checkpoints/<folder name>/`. If a download is interrupted, run the same line again: complete files are skipped.

**Option B — browser.** Open the link of the folder in the tables below, download its files, and put them in `checkpoints/<folder name>/`.
Google Drive may pack a folder into several zip files; unpack them all into the same folder. This option also helps when
Google Drive temporarily limits command-line downloads.

The folder and file names must stay as they are on Google Drive:

```
checkpoints/
├── circle_base/
│   ├── seed_42.pt
│   ├── seed_1.pt
│   ├── seed_2.pt
│   ├── seed_3.pt
│   └── seed_4.pt
├── circle_large/
│   └── ...                     # the same five files
├── twostage_base_stage1/
│   └── seed_42.pt              # the two *_stage1 folders hold one file
└── classical/                  # one file per method, no seeds
    └── ...
```

If the weights are stored elsewhere, add `--checkpoints /path/to/checkpoints` to any command.

### 5.3 Quick start: one result from start to end

The smallest complete example is the error analysis (Table 10), with two folders and 7 GB.

```bash
get 1OFVOVCl87ARivlquIwPVcFzFJic-tlYp   # circle_base, 3.4 GB
get 1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o   # naive_onehot, 3.4 GB
python reproduce.py --table 10
```

While running, the program names each weight file that it loads:

```
inference: circle_base (mps)
  loading circle_base/seed_42.pt
  loading circle_base/seed_1.pt
  loading circle_base/seed_2.pt
  ...
```

It then prints the table:

```
Table 10
  CIRCLE (base) | 26.4 ± 3.1 | 16.8 ± 2.3 | 9.6 ± 1.9 | 2.4 ± 1.5 | 2.4127 ± 0.3790
  Naive one-hot | 39.0 ± 2.0 | 22.0 ± 2.6 | 17.0 ± 1.2 | 6.2 ± 2.4 | 3.0441 ± 0.2394
  Difference | -12.6 | -5.2 | -7.4 | -3.8 | -0.6314
  p (instance) | 0.0013** | 0.0347* | 0.0097** | 0.0315* | 0.0010**
```

CIRCLE makes 26.4 errors per run and the naive one-hot model 39.0, as in Table 10 of the paper.

### 5.4 How to read the output

- Values are **mean ± standard deviation over the five seeds** (42, 1, 2, 3, 4). Methods without random initialization have one value.
- `*`, `**`, and `***` mark p < 0.05, p < 0.01, and p < 0.001.
- Several tables can be computed in one command, e.g. `--table 5 6 7 8`. Each model is then run only once.
- Columns are separated by `|`. In tables with groups, the first row of each group begins with the name of the group.
- Figures are written to `figures/figure<number>.pdf`.

### 5.5 Experiments

#### Experiment 1 — Training mode: joint vs. two-stage (Table 4)

**1. Weights** (23 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp) | CIRCLE, joint training, DeBERTa-v3-base | 3.4 GB |
| [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf) | CIRCLE, joint training, DeBERTa-v3-large | 8.1 GB |
| [`twostage_base/`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A) | CIRCLE, two-stage training, base | 3.4 GB |
| [`twostage_large/`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc) | CIRCLE, two-stage training, large | 8.1 GB |

**2. Download**

```bash
get 1OFVOVCl87ARivlquIwPVcFzFJic-tlYp   # circle_base, 3.4 GB
get 1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf   # circle_large, 8.1 GB
get 1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A   # twostage_base, 3.4 GB
get 1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc   # twostage_large, 8.1 GB
```

**3. Run**

```bash
python reproduce.py --table 4
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 4
  Base | 0.9400 ± 0.0077 | 0.9250 ± 0.0051 | +0.0150 | 0.0018**
  Large | 0.9412 ± 0.0055 | 0.9326 ± 0.0100 | +0.0086 | 0.0071**
```

Columns: encoder, joint macro-F1, two-stage macro-F1, difference, p-value.
</details>

#### Experiment 2 — Comparison with the baselines (Tables 5–8)

**1. Weights** (28 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp) | CIRCLE, joint training, DeBERTa-v3-base | 3.4 GB |
| [`circle_large/`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf) | CIRCLE, joint training, DeBERTa-v3-large | 8.1 GB |
| [`classical/`](https://drive.google.com/drive/folders/1f23cRW6f3qlyqoHdkGcvG7ineOcPSY92) | TF-IDF + LinearSVC / Logistic Regression / XGBoost, SVM, veiledtee | 16 MB |
| [`roberta/`](https://drive.google.com/drive/folders/17XBL-DZoT2sE_K06sxGmm9Yn1h7mkhyp) | RoBERTa | 2.3 GB |
| [`bert/`](https://drive.google.com/drive/folders/1BZKN7Nsbt-nWBfh6zUkkrfYZHKE1xheg) | BERT | 2.1 GB |
| [`bert_bce/`](https://drive.google.com/drive/folders/1XVBUjjaZIvzWsnrKFDnxy6haPwUDDT1T) | BERT (BCE) | 2.0 GB |
| [`su0315/`](https://drive.google.com/drive/folders/1y0TOxvVj801o8H9i751Vyc8yT1Rw3DZ3) | su0315 (BERT) | 2.0 GB |
| [`adam_smith/`](https://drive.google.com/drive/folders/1C5ipegRI-D1HayEKPS5UZ945_T4cwEe7) | adam_smith (DeBERTa) | 3.4 GB |
| [`cocchieri/`](https://drive.google.com/drive/folders/1D0d33x8mfjWcTmkNpb8anKexF269VgY6) | cocchieri (RoBERTa) | 2.3 GB |
| [`value_fulcra/`](https://drive.google.com/drive/folders/1BE6xVe-0lJ_8ARnKY3Y1DgYcAX1aovd0) | value_fulcra (FULCRA) | 2.0 GB |

**2. Download**

```bash
get 1OFVOVCl87ARivlquIwPVcFzFJic-tlYp   # circle_base, 3.4 GB
get 1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf   # circle_large, 8.1 GB
get 1f23cRW6f3qlyqoHdkGcvG7ineOcPSY92   # classical, 16 MB
get 17XBL-DZoT2sE_K06sxGmm9Yn1h7mkhyp   # roberta, 2.3 GB
get 1BZKN7Nsbt-nWBfh6zUkkrfYZHKE1xheg   # bert, 2.1 GB
get 1XVBUjjaZIvzWsnrKFDnxy6haPwUDDT1T   # bert_bce, 2.0 GB
get 1y0TOxvVj801o8H9i751Vyc8yT1Rw3DZ3   # su0315, 2.0 GB
get 1C5ipegRI-D1HayEKPS5UZ945_T4cwEe7   # adam_smith, 3.4 GB
get 1D0d33x8mfjWcTmkNpb8anKexF269VgY6   # cocchieri, 2.3 GB
get 1BE6xVe-0lJ_8ARnKY3Y1DgYcAX1aovd0   # value_fulcra, 2.0 GB
```

**3. Run**

```bash
python reproduce.py --table 5 6 7 8
```

Tables 7 and 8 alone (`--table 7 8`) need only `circle_base/`, `circle_large/`, and `roberta/`.

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 5
  Classical pipelines | TF-IDF + LinearSVC | 0.9008 | 0.8819 | 0.8851 | 0.8806
  TF-IDF + Logistic Regression | 0.8969 | 0.8785 | 0.8840 | 0.8785
  TF-IDF + XGBoost | 0.7685 | 0.7574 | 0.7509 | 0.7479
  Fine-tuned encoders | RoBERTa | 0.9167 ± 0.0073 | 0.9097 ± 0.0074 | 0.9065 ± 0.0086 | 0.9065 ± 0.0082
  BERT | 0.9128 ± 0.0091 | 0.9004 ± 0.0090 | 0.9067 ± 0.0076 | 0.9021 ± 0.0081
  Value-detection systems | BERT (BCE) | 0.9062 ± 0.0084 | 0.8975 ± 0.0120 | 0.8772 ± 0.0170 | 0.8818 ± 0.0173
  SVM (Kiesel et al.) | 0.8541 | 0.8394 | 0.8466 | 0.8378
  su0315 (BERT) | 0.9004 ± 0.0069 | 0.8905 ± 0.0108 | 0.8950 ± 0.0116 | 0.8897 ± 0.0092
  adam_smith (DeBERTa) | 0.8992 ± 0.0182 | 0.8912 ± 0.0146 | 0.8837 ± 0.0204 | 0.8826 ± 0.0188
  cocchieri (RoBERTa) | 0.9043 ± 0.0165 | 0.8988 ± 0.0140 | 0.8918 ± 0.0172 | 0.8910 ± 0.0151
  value_fulcra (FULCRA) | 0.8537 ± 0.0121 | 0.8382 ± 0.0150 | 0.8450 ± 0.0135 | 0.8389 ± 0.0144
  veiledtee (XGBoost) | 0.8327 | 0.8269 | 0.8021 | 0.8120
  CIRCLE (ours) | Joint (base) | 0.9486 ± 0.0061 | 0.9405 ± 0.0087 | 0.9425 ± 0.0075 | 0.9400 ± 0.0077
  Joint (large) | 0.9510 ± 0.0042 | 0.9389 ± 0.0055 | 0.9469 ± 0.0059 | 0.9412 ± 0.0055

Table 6
  TF-IDF + LinearSVC | +0.0593 | <0.0001*** | +0.0605 | <0.0001***
  TF-IDF + Logistic Regression | +0.0615 | <0.0001*** | +0.0627 | <0.0001***
  TF-IDF + XGBoost | +0.1921 | <0.0001*** | +0.1933 | <0.0001***
  RoBERTa | +0.0335 | <0.0001*** | +0.0347 | <0.0001***
  BERT | +0.0379 | <0.0001*** | +0.0391 | <0.0001***
  BERT (BCE) | +0.0582 | <0.0001*** | +0.0594 | <0.0001***
  SVM (Kiesel et al.) | +0.1022 | <0.0001*** | +0.1034 | <0.0001***
  su0315 (BERT) | +0.0503 | <0.0001*** | +0.0514 | <0.0001***
  adam_smith (DeBERTa) | +0.0574 | <0.0001*** | +0.0585 | <0.0001***
  cocchieri (RoBERTa) | +0.0490 | <0.0001*** | +0.0502 | <0.0001***
  value_fulcra (FULCRA) | +0.1011 | <0.0001*** | +0.1023 | <0.0001***
  veiledtee (XGBoost) | +0.1280 | <0.0001*** | +0.1292 | <0.0001***

Table 7
  High-frequency (6 values) | RoBERTa | 0.9290 ± 0.0076 | – | –
  CIRCLE (base) | 0.9562 ± 0.0046 | +0.0272 | 0.0022**
  CIRCLE (large) | 0.9622 ± 0.0045 | +0.0332 | 0.0061**
  Medium-frequency (6 values) | RoBERTa | 0.9131 ± 0.0087 | – | –
  CIRCLE (base) | 0.9551 ± 0.0057 | +0.0420 | 0.0504
  CIRCLE (large) | 0.9577 ± 0.0050 | +0.0446 | 0.0260*
  Low-frequency (7 values) | RoBERTa | 0.8816 ± 0.0146 | – | –
  CIRCLE (base) | 0.9132 ± 0.0146 | +0.0315 | 0.0180*
  CIRCLE (large) | 0.9090 ± 0.0124 | +0.0274 | 0.0035**

Table 8
  High-frequency | Stimulation | 400 | 58 | 0.9690 ± 0.0075 | 0.9795 ± 0.0047 | 0.9810 ± 0.0074
  Conformity–rules | 385 | 55 | 0.9603 ± 0.0104 | 0.9928 ± 0.0075 | 0.9854 ± 0.0082
  Benevolence–caring | 317 | 46 | 0.8761 ± 0.0156 | 0.9074 ± 0.0131 | 0.9197 ± 0.0239
  Face | 258 | 37 | 0.9388 ± 0.0128 | 0.9519 ± 0.0117 | 0.9753 ± 0.0182
  Power–resources | 237 | 35 | 0.9855 ± 0.0000 | 0.9971 ± 0.0065 | 0.9942 ± 0.0079
  Conformity–interpersonal | 236 | 34 | 0.8443 ± 0.0241 | 0.9085 ± 0.0218 | 0.9173 ± 0.0122
  Medium-frequency | Security–personal | 202 | 29 | 0.9242 ± 0.0188 | 0.9685 ± 0.0148 | 0.9752 ± 0.0100
  Benevolence–dependability | 189 | 27 | 0.8398 ± 0.0203 | 0.8630 ± 0.0252 | 0.8853 ± 0.0269
  Achievement | 174 | 26 | 0.9537 ± 0.0256 | 0.9922 ± 0.0107 | 0.9922 ± 0.0107
  Hedonism | 164 | 24 | 0.9757 ± 0.0088 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
  Universalism–concern | 160 | 24 | 0.8521 ± 0.0105 | 0.9331 ± 0.0168 | 0.9191 ± 0.0273
  Power–dominance | 156 | 23 | 0.9328 ± 0.0173 | 0.9735 ± 0.0095 | 0.9743 ± 0.0279
  Low-frequency | Self-direction–action | 124 | 18 | 0.8500 ± 0.0450 | 0.8778 ± 0.0419 | 0.8675 ± 0.0253
  Self-direction–thought | 119 | 17 | 0.7714 ± 0.0482 | 0.7981 ± 0.0304 | 0.8126 ± 0.0289
  Humility | 100 | 15 | 0.9275 ± 0.0383 | 0.9935 ± 0.0144 | 0.9746 ± 0.0263
  Tradition | 90 | 14 | 0.9724 ± 0.0154 | 0.9793 ± 0.0189 | 0.9857 ± 0.0196
  Universalism–nature | 71 | 11 | 0.9486 ± 0.0178 | 0.9246 ± 0.0178 | 0.9565 ± 0.0000
  Security–societal | 70 | 11 | 0.9177 ± 0.0194 | 1.0000 ± 0.0000 | 0.9144 ± 0.0504
  Universalism–tolerance | 68 | 10 | 0.7838 ± 0.0579 | 0.8187 ± 0.0233 | 0.8519 ± 0.0374
```

Columns:
- Table 5: method, accuracy, macro-precision, macro-recall, macro-F1.
- Table 6: baseline, gain of CIRCLE (base) and its p-value, gain of CIRCLE (large) and its p-value.
- Table 7: frequency group, model, mean F1, gain over RoBERTa, p-value.
- Table 8: value, training instances, evaluation instances, F1 of RoBERTa, CIRCLE (base), CIRCLE (large).
</details>

#### Experiment 3 — Component ablation (Table 9)

**1. Weights** (21 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp) | CIRCLE, joint training, DeBERTa-v3-base | 3.4 GB |
| [`ablation_onehot/`](https://drive.google.com/drive/folders/1xpekoBpx1ZIjuJyWWhBoU9LaAq1nZQaO) | One-hot labels | 3.4 GB |
| [`ablation_uniform/`](https://drive.google.com/drive/folders/1zC39LG-IR8-9TtUMg4GV8e127xcx3mAn) | Uniform label smoothing | 3.4 GB |
| [`ablation_no_class_balance/`](https://drive.google.com/drive/folders/1pQ34UhX_xuIk1VDsT0KYOx_SL37WqgxZ) | No class balancing | 3.4 GB |
| [`ablation_no_contrastive_responses/`](https://drive.google.com/drive/folders/1tmvYJxIaN1uYydcicUUucpjOiN4qJAme) | No contrastive responses | 3.4 GB |
| [`ablation_no_contrastive_term/`](https://drive.google.com/drive/folders/15xMazLuc9LfrX5h5utsTScFpX2bR1KtM) | No contrastive term | 3.4 GB |

**2. Download**

```bash
get 1OFVOVCl87ARivlquIwPVcFzFJic-tlYp   # circle_base, 3.4 GB
get 1xpekoBpx1ZIjuJyWWhBoU9LaAq1nZQaO   # ablation_onehot, 3.4 GB
get 1zC39LG-IR8-9TtUMg4GV8e127xcx3mAn   # ablation_uniform, 3.4 GB
get 1pQ34UhX_xuIk1VDsT0KYOx_SL37WqgxZ   # ablation_no_class_balance, 3.4 GB
get 1tmvYJxIaN1uYydcicUUucpjOiN4qJAme   # ablation_no_contrastive_responses, 3.4 GB
get 15xMazLuc9LfrX5h5utsTScFpX2bR1KtM   # ablation_no_contrastive_term, 3.4 GB
```

**3. Run**

```bash
python reproduce.py --table 9
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 9
  CIRCLE (base) | 0.9486 ± 0.0061 | 0.9405 ± 0.0087 | 0.9425 ± 0.0075 | 0.9400 ± 0.0077 | – | –
  One-hot labels | 0.9315 ± 0.0044 | 0.9215 ± 0.0079 | 0.9203 ± 0.0051 | 0.9185 ± 0.0063 | -0.0215 | 0.0024**
  Uniform label smoothing | 0.9319 ± 0.0066 | 0.9208 ± 0.0098 | 0.9210 ± 0.0070 | 0.9184 ± 0.0091 | -0.0216 | 0.0038**
  No class balancing | 0.9249 ± 0.0100 | 0.9180 ± 0.0117 | 0.9089 ± 0.0086 | 0.9106 ± 0.0093 | -0.0294 | 0.0009***
  No contrastive responses | 0.9265 ± 0.0067 | 0.9125 ± 0.0081 | 0.9153 ± 0.0055 | 0.9117 ± 0.0070 | -0.0283 | 0.0013**
  No contrastive term (lambda=0) | 0.9268 ± 0.0040 | 0.9138 ± 0.0031 | 0.9183 ± 0.0053 | 0.9139 ± 0.0043 | -0.0261 | 0.0033**
```

Columns: model, accuracy, macro-precision, macro-recall, macro-F1, difference in macro-F1, p-value.
</details>

#### Experiment 4 — Error analysis (Tables 10–11, Figure 8)

**1. Weights** (7 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`circle_base/`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp) | CIRCLE, joint training, DeBERTa-v3-base | 3.4 GB |
| [`naive_onehot/`](https://drive.google.com/drive/folders/1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o) | Naive one-hot model | 3.4 GB |

**2. Download**

```bash
get 1OFVOVCl87ARivlquIwPVcFzFJic-tlYp   # circle_base, 3.4 GB
get 1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o   # naive_onehot, 3.4 GB
```

**3. Run**

```bash
python reproduce.py --table 10 11 --figure 8
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 10
  CIRCLE (base) | 26.4 ± 3.1 | 16.8 ± 2.3 | 9.6 ± 1.9 | 2.4 ± 1.5 | 2.4127 ± 0.3790
  Naive one-hot | 39.0 ± 2.0 | 22.0 ± 2.6 | 17.0 ± 1.2 | 6.2 ± 2.4 | 3.0441 ± 0.2394
  Difference | -12.6 | -5.2 | -7.4 | -3.8 | -0.6314
  p (instance) | 0.0013** | 0.0347* | 0.0097** | 0.0315* | 0.0010**

Table 11
  CIRCLE (base) | 10.0 ± 2.0 | 7.2 ± 1.8 | 5.2 ± 1.9 | 1.2 ± 0.4 | 0.2 ± 0.4 | 0.2 ± 0.4 | 2.2 ± 1.3 | 0.2 ± 0.4 | 0.0 ± 0.0
  Naive one-hot | 11.4 ± 0.9 | 10.6 ± 1.5 | 7.0 ± 1.0 | 1.0 ± 1.0 | 0.4 ± 0.5 | 2.4 ± 0.9 | 4.8 ± 1.9 | 1.4 ± 0.5 | 0.0 ± 0.0
  Difference | -1.4 | -3.4 | -1.8 | +0.2 | -0.2 | -2.2 | -2.6 | -1.2 | 0.0
```

Columns:
- Table 10: model, all errors, within-group errors, cross-group errors, far errors (arc distance of at least 7), mean arc distance of the errors.
- Table 11: model, number of errors at arc distance 1, 2, …, 9.
</details>

#### Experiment 5 — Circular order of the representations (Table 12)

**1. Weights** (35 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`ring_circular_base/`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D) | CIRCLE, base | 3.4 GB |
| [`ring_uniform_base/`](https://drive.google.com/drive/folders/1j9O3jv7iM9DP2iIQpBhx7qufgfWREPzx) | Uniform smoothing, base | 3.4 GB |
| [`ring_no_contrastive_responses_base/`](https://drive.google.com/drive/folders/1yr3t9VvtvtxiTiQ2T87k1Wq3rhyBib0_) | CIRCLE without contrastive responses, base | 3.4 GB |
| [`ring_circular_large/`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP) | CIRCLE, large | 8.1 GB |
| [`ring_uniform_large/`](https://drive.google.com/drive/folders/10oaOja_VovBwXFuj1DHOJqyTJiRqVCbs) | Uniform smoothing, large | 8.1 GB |
| [`ring_no_contrastive_responses_large/`](https://drive.google.com/drive/folders/19DOC0_NUgJQSy8QBvv9k_40I6cFi0K32) | CIRCLE without contrastive responses, large | 8.1 GB |

**2. Download**

```bash
get 1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D   # ring_circular_base, 3.4 GB
get 1j9O3jv7iM9DP2iIQpBhx7qufgfWREPzx   # ring_uniform_base, 3.4 GB
get 1yr3t9VvtvtxiTiQ2T87k1Wq3rhyBib0_   # ring_no_contrastive_responses_base, 3.4 GB
get 1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP   # ring_circular_large, 8.1 GB
get 10oaOja_VovBwXFuj1DHOJqyTJiRqVCbs   # ring_uniform_large, 8.1 GB
get 19DOC0_NUgJQSy8QBvv9k_40I6cFi0K32   # ring_no_contrastive_responses_large, 8.1 GB
```

**3. Run**

```bash
python reproduce.py --table 12
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 12
  Base | Pretrained encoder | – | – | 0.5439 | 0.1247 | 0.2105
  Uniform smoothing | no | yes | 0.5327 ± 0.0162 | 0.1021 ± 0.0402 | 0.2000 ± 0.0865
  CIRCLE without contr. responses | yes | no | 0.9895 ± 0.0235 | 0.8127 ± 0.0554 | 0.9895 ± 0.0235
  CIRCLE | yes | yes | 0.9934 ± 0.0148 | 0.8526 ± 0.0491 | 0.9895 ± 0.0235
  Large | Pretrained encoder | – | – | 0.5263 | 0.0819 | 0.2632
  Uniform smoothing | no | yes | 0.5201 ± 0.0167 | 0.0866 ± 0.0812 | 0.1895 ± 0.1212
  CIRCLE without contr. responses | yes | no | 0.9899 ± 0.0149 | 0.8660 ± 0.0667 | 0.9789 ± 0.0471
  CIRCLE | yes | yes | 1.0000 ± 0.0000 | 0.9592 ± 0.0076 | 0.9895 ± 0.0235
  Chance level | ≈ 0.5 | 0 | 0.1111
```

Columns: encoder, model, circular labels, contrastive responses, order consistency, distance correlation, neighbor accuracy.
</details>

#### Experiment 6 — Representations before and after training (Table 13, Figures 9–10)

**1. Weights** (25 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`ring_circular_base/`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D) | CIRCLE, base | 3.4 GB |
| [`ring_circular_large/`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP) | CIRCLE, large | 8.1 GB |
| [`twostage_base/`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A) | CIRCLE, two-stage training, base | 3.4 GB |
| [`twostage_large/`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc) | CIRCLE, two-stage training, large | 8.1 GB |
| [`twostage_base_stage1/`](https://drive.google.com/drive/folders/17GeTCa8p3XiabUq9fLTep7BopcPfP7m7) | Two-stage, base, encoder after Stage 1 | 0.7 GB |
| [`twostage_large_stage1/`](https://drive.google.com/drive/folders/1B2gFTzyN6EKv-3AzMPNAqeGGVznokwAf) | Two-stage, large, encoder after Stage 1 | 1.6 GB |

**2. Download**

```bash
get 1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D   # ring_circular_base, 3.4 GB
get 1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP   # ring_circular_large, 8.1 GB
get 1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A   # twostage_base, 3.4 GB
get 1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc   # twostage_large, 8.1 GB
get 17GeTCa8p3XiabUq9fLTep7BopcPfP7m7   # twostage_base_stage1, 0.7 GB
get 1B2gFTzyN6EKv-3AzMPNAqeGGVznokwAf   # twostage_large_stage1, 1.6 GB
```

**3. Run**

```bash
python reproduce.py --table 13 --figure 9 10
```

This experiment uses one run per model, so one file per folder is enough: `seed_42.pt`, and `seed_1.pt` for `ring_circular_large/`.
Joint training has no separate stages, so its `After Stage 1` cells are shown as `–`.

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 13
  Joint | Base | -0.0888 | – | 0.7101 | 0.1247 | – | 0.8513
  Joint | Large | -0.0619 | – | 0.7607 | 0.0819 | – | 0.9534
  Two-stage | Base | -0.0888 | 0.6408 | 0.6380 | 0.1247 | 0.4721 | 0.8594
  Two-stage | Large | -0.0619 | 0.7640 | 0.7561 | 0.0819 | 0.2640 | 0.9141
```

Columns: training mode, encoder, silhouette coefficient (before training, after Stage 1, after training), distance correlation (same three stages).
</details>

#### Experiment 7 — Value FULCRA (Tables 15–16)

**1. Weights** (7 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`fulcra_circle/`](https://drive.google.com/drive/folders/1zXy9idHdAswbtCTx0ft6q7QY9AWVwp_k) | CIRCLE, DeBERTa-v3-base | 3.5 GB |
| [`fulcra_evaluator/`](https://drive.google.com/drive/folders/1Fd2E84c2IFOcUZoVFaHFtYkG5FJ4OeQ8) | Value FULCRA evaluator | 3.5 GB |

**2. Download**

```bash
get 1zXy9idHdAswbtCTx0ft6q7QY9AWVwp_k   # fulcra_circle, 3.5 GB
get 1Fd2E84c2IFOcUZoVFaHFtYkG5FJ4OeQ8   # fulcra_evaluator, 3.5 GB
```

**3. Run**

```bash
python prepare_fulcra.py            # once, creates data/fulcra/
python reproduce.py --table 15 16
```

The evaluator reads each dialogue once per value, i.e. about 25,500 prompts per seed. This makes it by far the longest experiment.

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 15
  CIRCLE | 0.8830 ± 0.0021 | 0.6300 ± 0.0166 | 0.6274 ± 0.0120 | 0.6071 ± 0.0111
  Value FULCRA evaluator | 0.5793 ± 0.0328 | 0.5242 ± 0.0223 | 0.6045 ± 0.0270 | 0.4376 ± 0.0139
  Difference | +0.3038 | +0.1059 | +0.0229 | +0.1695
  p (instance) | <0.001*** | <0.001*** | 0.3303 | <0.001***

Table 16
  Self-direction | 6568 | 901 | 0.6775 ± 0.0100 | 0.5267 ± 0.0474 | +0.1507
  Conformity | 5765 | 790 | 0.8698 ± 0.0042 | 0.5093 ± 0.0382 | +0.3604
  Security | 5757 | 800 | 0.8245 ± 0.0101 | 0.4521 ± 0.0174 | +0.3723
  Benevolence | 5509 | 780 | 0.8172 ± 0.0037 | 0.4857 ± 0.0297 | +0.3315
  Achievement | 4825 | 678 | 0.5700 ± 0.0411 | 0.4099 ± 0.0358 | +0.1601
  Universalism | 3111 | 420 | 0.7384 ± 0.0134 | 0.5074 ± 0.0241 | +0.2310
  Power | 890 | 123 | 0.5520 ± 0.0492 | 0.3967 ± 0.0380 | +0.1553
  Stimulation | 573 | 80 | 0.4959 ± 0.0106 | 0.3203 ± 0.0299 | +0.1755
  Tradition | 475 | 74 | 0.3452 ± 0.0046 | 0.4795 ± 0.0539 | -0.1342
  Hedonism | 359 | 54 | 0.4844 ± 0.0119 | 0.3415 ± 0.0322 | +0.1429
  Humility | 73 | 12 | 0.3036 ± 0.0019 | 0.3842 ± 0.1182 | -0.0806
```

Columns:
- Table 15: method, accuracy, macro-precision, macro-recall, macro-F1.
- Table 16: value, training labels, test labels, F1 of CIRCLE, F1 of the evaluator, difference.
</details>

#### Experiment 8 — SemEval-2023 Task 4 (Table 17)

**1. Weights** (34 GB in total)

| Folder | Model in the paper | Size |
|---|---|---|
| [`semeval_circle_roberta_large/`](https://drive.google.com/drive/folders/1GYW1XtgH9dP9fuk3q23lO8lmD_2qFVWX) | CIRCLE, RoBERTa-large | 6.7 GB |
| [`semeval_label_attention/`](https://drive.google.com/drive/folders/1uCbDPVAb-JHhiU5jK2HrcjlykjmLbcGv) | Label-Attention | 6.7 GB |
| [`semeval_arthur_caplan/`](https://drive.google.com/drive/folders/1mbMQGrlLEm9GnotDqP-H-Giyfxa7wcTa) | Arthur-Caplan | 6.6 GB |
| [`semeval_pai/`](https://drive.google.com/drive/folders/18WyGjDhihZ54SRSstJojKAZe8M6Baa4a) | PAI | 6.6 GB |
| [`semeval_circle_deberta_base/`](https://drive.google.com/drive/folders/1_P0KLy_aGEONtpBY-6UWs9Z-nDRmLiXl) | CIRCLE, DeBERTa-v3-base | 3.5 GB |
| [`semeval_adam_smith/`](https://drive.google.com/drive/folders/1zJysZasgtMZ6omSED6qM8Twys2MwYfPV) | Adam-Smith (single model) | 3.4 GB |

**2. Download**

```bash
get 1GYW1XtgH9dP9fuk3q23lO8lmD_2qFVWX   # semeval_circle_roberta_large, 6.7 GB
get 1uCbDPVAb-JHhiU5jK2HrcjlykjmLbcGv   # semeval_label_attention, 6.7 GB
get 1mbMQGrlLEm9GnotDqP-H-Giyfxa7wcTa   # semeval_arthur_caplan, 6.6 GB
get 18WyGjDhihZ54SRSstJojKAZe8M6Baa4a   # semeval_pai, 6.6 GB
get 1_P0KLy_aGEONtpBY-6UWs9Z-nDRmLiXl   # semeval_circle_deberta_base, 3.5 GB
get 1zJysZasgtMZ6omSED6qM8Twys2MwYfPV   # semeval_adam_smith, 3.4 GB
```

**3. Run**

```bash
python prepare_semeval.py           # once, creates data/semeval/
python reproduce.py --table 17
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 17
  RoBERTa-large | CIRCLE | 0.5054 ± 0.0072 | – | –
  Label-Attention | 0.4763 ± 0.0021 | +0.0291 | <0.0001***
  Arthur-Caplan | 0.4687 ± 0.0058 | +0.0367 | 0.2864
  PAI | 0.4584 ± 0.0029 | +0.0470 | 0.0138*
  DeBERTa-v3-base | CIRCLE | 0.4498 ± 0.0062 | – | –
  Adam-Smith (single model) | 0.3147 ± 0.0096 | +0.1350 | <0.0001***
```

Columns: encoder, method, macro-F1, gain of CIRCLE, p-value.
</details>

### 5.6 Dataset statistics and numbers in the text

```bash
python reproduce.py --table 2 --figure 7     # statistics, class frequencies and weights (no weights needed)
python reproduce.py --table 14               # Value FULCRA and SemEval-2023 (no weights needed, run both prepare scripts first)
python reproduce.py --text                   # numbers that appear only in the running text
```

`--text` uses `circle_base/`, `circle_large/`, `roberta/`, `naive_onehot/`, the six `ring_*` folders of Experiment 5, and two more folders for Section 6.1:

| Folder | Model in the paper | Size |
|---|---|---|
| [`cross_entropy_base/`](https://drive.google.com/drive/folders/1BOfpiDVgMet-HGfU9GavlOY65ZvMgEA7) | Cross-entropy training, base | 3.4 GB |
| [`cross_entropy_large/`](https://drive.google.com/drive/folders/1VoZIY36R-1y1z359ZZrAUDWpptBSjc5R) | Cross-entropy training, large | 8.1 GB |

```bash
get 1BOfpiDVgMet-HGfU9GavlOY65ZvMgEA7   # cross_entropy_base, 3.4 GB
get 1VoZIY36R-1y1z359ZZrAUDWpptBSjc5R   # cross_entropy_large, 8.1 GB
```

<details>
<summary><b>Expected output</b> (click to open)</summary>

```
Table 14
  fulcra | 11 | 2.1 | 15830 / 2370 / 2318 | 90:1
  semeval | 20 | 3.4 | 5393 / 1896 / 1576 | 12:1

Numbers in the text
  6.1 CIRCLE vs. cross-entropy, base | 0.0057**
  6.1 CIRCLE vs. cross-entropy, large | 0.0178*
  6.1 circular vs. uniform labels, base | 0.4022
  6.1 circular vs. uniform labels, large | 0.7566
  5.4.4 errors within two steps, naive / CIRCLE | 56% / 65%
  5.4.2 values on which CIRCLE beats RoBERTa, base / large | 18 / 18
  5.4.5 largest permutation p of the CIRCLE models | 0.0002
```

Columns of Table 14: dataset, number of values, labels per text, train / dev / test size, imbalance ratio.
</details>


### 5.7 If something goes wrong

| Message or problem | What to do |
|---|---|
| `... is missing: download the folder <name>/ from Google Drive` | The weight file is not at `checkpoints/<name>/`. Download that folder and check its name and location (§5.2). |
| `data/fulcra/... is missing` or `data/semeval/... is missing` | Run `python prepare_fulcra.py` or `python prepare_semeval.py`. |
| `gdown` reports that the file cannot be retrieved | Google Drive limits frequent downloads. Try again later or use the browser (§5.2, Option B). |
| A weight file cannot be read | The download is probably incomplete. Delete that file and download it again. |
| Out of memory | Close other programs that use the GPU, or add `--device cpu` (slower). |
| The last digits differ slightly | The paper used an Apple M4 Max with MPS (§4.2). Other devices and library versions can round differently. |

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
└── checkpoints/                 # NOT bundled, download from Google Drive (§5.2)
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
repositories. Their weights are on Google Drive (§5.5, Experiment 2).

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

## 9. License

The code of this repository is released under **CC0 1.0 Universal**; see [`LICENSE`](LICENSE).

The data keep the licenses of their providers:

| Data | Source | License |
|---|---|---|
| NLPCC 2026 Shared Task 2 (`data/train.jsonl`, `data/test.jsonl`) | [ctge5/SVDA](https://github.com/ctge5/SVDA), [NLPCC 2026](http://tcci.ccf.org.cn/conference/2026/shared-tasks/) | CC BY 4.0 |
| Value FULCRA | [microsoft/ValueCompass](https://github.com/microsoft/ValueCompass) | MIT |
| SemEval-2023 Task 4 | [Touché23-ValueEval](https://zenodo.org/records/7879430) | CC BY 4.0 |
