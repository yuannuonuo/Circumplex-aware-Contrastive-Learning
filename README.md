# CIRCLE: A Circumplex-Aware Contrastive Learning Framework for Fine-grained Human Value Identification in LLM-Generated Content

CIRCLE identifies which of the 19 refined Schwartz values an LLM response expresses. It combines three components:
circular soft labels that follow the order of the values on the circle, a supervised contrastive loss with contrastive
responses as hard negatives, and class-balanced weighting.

This repository reproduces the results reported in the paper. There are two levels, and neither involves training:

| | What it does | What you need | Time |
|---|---|---|---|
| **A. Tables and figures** | Recomputes the result tables from the released model outputs and compares every cell with the paper | This repository, CPU | under a minute |
| **B. Predictions** (optional) | Reruns the released checkpoints and compares the predictions with the released ones | Checkpoints from Google Drive | minutes per model |

## Contents

1. [Project structure](#1-project-structure)
2. [Requirements](#2-requirements)
3. [Download and install](#3-download-and-install)
4. [Reproduce the tables and figures](#4-reproduce-the-tables-and-figures)
5. [Rerun the checkpoints (optional)](#5-rerun-the-checkpoints-optional)
6. [Data and output formats](#6-data-and-output-formats)
7. [Method and parameters](#7-method-and-parameters)
8. [Sources of the baselines](#8-sources-of-the-baselines)

## 1. Project structure

```
.
├── reproduce.py          Tables 2 and 4–16, numbers in the text, Figures 7–10
├── infer.py              predictions from the checkpoints
├── paper_tables.json     the numbers printed in the paper, used for the comparison
├── requirements.txt
├── src/
│   ├── values.py         the 19 values, their circular order, soft labels, class weights
│   ├── model.py          model and training objective
│   └── figures.py        Figures 7–10
├── data/
│   ├── train.jsonl       3,520 training instances
│   └── test.jsonl        514 evaluation instances
├── results/              released model outputs
│   ├── nlpcc/            NLPCC 2026 Shared Task 2, Track 1 (main dataset)
│   ├── fulcra/           Value FULCRA
│   └── semeval/          SemEval-2023 Task 4
├── figures/              Figures 7–10 as PDF
└── checkpoints/          not in the repository, see Section 5
```

## 2. Requirements

- Python 3.10 or later. No GPU is needed.
- Level A: `numpy`, `scipy`, `scikit-learn`, `matplotlib`.
- Level B: additionally `torch`, `transformers`, `sentencepiece`, `protobuf`, `gdown`.

The results were checked with Python 3.13, numpy 2.1.3, scipy 1.15.3, scikit-learn 1.6.1, torch 2.9.0 and transformers 4.57.1,
and again with numpy 2.6.0, scipy 1.18.1, scikit-learn 1.10.0, torch 2.16.0 and transformers 5.27.1.

## 3. Download and install

```bash
git clone --depth 1 https://github.com/yuannuonuo/Circumplex-aware-Contrastive-Learning.git
cd Circumplex-aware-Contrastive-Learning

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For level A alone, `pip install numpy scipy scikit-learn matplotlib` is enough.

## 4. Reproduce the tables and figures

```bash
python reproduce.py              # all tables and the numbers in the text
python reproduce.py --table 9    # one table
python reproduce.py --figures    # Figures 7–10, written to figures/
```

Each table is printed and followed by the result of the comparison. A full run ends with

```
528/528 table cells identical to the paper
```

| Paper | Content | Input |
|---|---|---|
| Table 2, Figure 7 | Dataset statistics, label distribution | `data/` |
| Table 4 | Joint and two-stage training | `results/nlpcc/predictions.npz` |
| Tables 5, 6 | Comparison with the baselines, significance tests | `results/nlpcc/predictions.npz` |
| Tables 7, 8 | Frequency groups, per-class F1 | `results/nlpcc/predictions.npz` |
| Table 9 | Ablation | `results/nlpcc/predictions.npz` |
| Tables 10, 11, Figure 8 | Errors on the value circle | `results/nlpcc/predictions.npz` |
| Table 12 | Circular order of the learned representations | `results/nlpcc/embeddings_*.npz` |
| Table 13, Figures 9, 10 | Representations before, during and after training | `results/nlpcc/stages_*.npz` |
| Table 14 | The two additional datasets | `results/{fulcra,semeval}/labels.npz` |
| Table 15 | Results on Value FULCRA | `results/fulcra/predictions.npz` |
| Table 16 | Results on SemEval-2023 Task 4 | `results/semeval/predictions.npz` |

Tables 4–13, 15 and 16 are compared with the paper automatically. Tables 2 and 14 are printed only.
Table 3 lists parameter settings, see Section 7.

## 5. Rerun the checkpoints (optional)

**Step 1. Download.** The checkpoints are on
[Google Drive](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6): 18 models with 5 seeds each, about 83 GB in total
(3.4 GB for `circle_base`, 8.1 GB for `circle_large`). Each model has its own folder, so you can download only the ones you need.
For example, CIRCLE (base):

```bash
mkdir -p checkpoints
gdown https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp -O checkpoints/
```

You can also download the files in the browser. Either way, they must end up as

```
checkpoints/circle_base/seed_42.pt
checkpoints/circle_base/seed_1.pt
...
```

**Step 2. Run.**

```bash
python infer.py --model circle_base                  # one model
python infer.py                                      # every model in checkpoints/
python infer.py --model circle_base --device cuda    # on a GPU (cuda or mps)
```

The tokenizer and the encoder configuration are fetched from Hugging Face on the first run. The output is one line per checkpoint:

```
circle_base                        seed 42  514/514 predictions identical
```

This is the result on the CPU, the default device.

| Checkpoint folder | Model | Table |
|---|---|---|
| [`circle_base`](https://drive.google.com/drive/folders/1OFVOVCl87ARivlquIwPVcFzFJic-tlYp) | CIRCLE (base) | 4–11 |
| [`circle_large`](https://drive.google.com/drive/folders/1yey7l0z_PEhIoDkEoruP9uGYpoUkuQQf) | CIRCLE (large) | 4–8 |
| [`twostage_base`](https://drive.google.com/drive/folders/1jq8V3yTZeIJD0Z3koilXQaP5ceQNzU8A) | Two-stage training (base) | 4 |
| [`twostage_large`](https://drive.google.com/drive/folders/1jvgCkg-Dll0n8g7cspNvywZSLdNb0xQc) | Two-stage training (large) | 4 |
| [`roberta`](https://drive.google.com/drive/folders/17XBL-DZoT2sE_K06sxGmm9Yn1h7mkhyp) | RoBERTa | 5–8 |
| [`bert`](https://drive.google.com/drive/folders/1BZKN7Nsbt-nWBfh6zUkkrfYZHKE1xheg) | BERT | 5, 6 |
| [`ablation_onehot`](https://drive.google.com/drive/folders/1xpekoBpx1ZIjuJyWWhBoU9LaAq1nZQaO) | One-hot labels | 9 |
| [`ablation_uniform`](https://drive.google.com/drive/folders/1zC39LG-IR8-9TtUMg4GV8e127xcx3mAn) | Uniform label smoothing | 9 |
| [`ablation_no_class_balance`](https://drive.google.com/drive/folders/1pQ34UhX_xuIk1VDsT0KYOx_SL37WqgxZ) | No class balancing | 9 |
| [`ablation_no_contrastive_responses`](https://drive.google.com/drive/folders/1tmvYJxIaN1uYydcicUUucpjOiN4qJAme) | No contrastive responses | 9 |
| [`ablation_no_contrastive_term`](https://drive.google.com/drive/folders/15xMazLuc9LfrX5h5utsTScFpX2bR1KtM) | No contrastive term | 9 |
| [`naive_onehot`](https://drive.google.com/drive/folders/1HtpyXtr0GNErM9Bxjv9g18cdg8YZFR7o) | Naive one-hot model | 10, 11 |
| [`cross_entropy_base`](https://drive.google.com/drive/folders/1BOfpiDVgMet-HGfU9GavlOY65ZvMgEA7) | Cross-entropy training (base) | Section 6.1 |
| [`cross_entropy_large`](https://drive.google.com/drive/folders/1VoZIY36R-1y1z359ZZrAUDWpptBSjc5R) | Cross-entropy training (large) | Section 6.1 |
| [`ring_circular_base`](https://drive.google.com/drive/folders/1QiHot9DBkL8HJSipP5ZcK6tH9zcDis0D) | Circular labels (base) | 12, Section 6.1 |
| [`ring_circular_large`](https://drive.google.com/drive/folders/1pEfn-CzFH7F0e8KfBvTkHmRJjMFvTRrP) | Circular labels (large) | 12, Section 6.1 |
| [`ring_uniform_base`](https://drive.google.com/drive/folders/1j9O3jv7iM9DP2iIQpBhx7qufgfWREPzx) | Uniform labels (base) | 12, Section 6.1 |
| [`ring_uniform_large`](https://drive.google.com/drive/folders/10oaOja_VovBwXFuj1DHOJqyTJiRqVCbs) | Uniform labels (large) | 12, Section 6.1 |

The other baselines and the models for Value FULCRA and SemEval-2023 are covered by their outputs in `results/`.

## 6. Data and output formats

Each line of `data/*.jsonl` is one instance:

| Field | Content |
|---|---|
| `Scenario`, `Question` | Context of the response |
| `Value` | Label, one of the 19 values |
| `Consistent Value Response` | Response that expresses the value; the only input of the classifier |
| `Contrastive Response` | Response to the same question that fits the value less well; used only as a negative in training |

`results/nlpcc/predictions.npz` holds one array per model with shape `(seeds, 514)`. The seeds are in the order 42, 1, 2, 3, 4;
methods without random initialization have one row. Labels are the integers 0–18 in the order of `CIRCULAR_ORDER` in `src/values.py`.

```python
import numpy as np
P = np.load("results/nlpcc/predictions.npz")
print(P.files)                   # model names
print(P["circle_base"].shape)    # (5, 514)
```

## 7. Method and parameters

| Component | Code | Parameters |
|---|---|---|
| Circular soft labels | `circular_soft_labels` in `src/values.py` | α = 0.85, σ = 2.0 |
| Class-balanced weights | `effective_number_weights` in `src/values.py` | β = 0.999 |
| Supervised contrastive loss | `supcon_loss` in `src/model.py` | τ = 0.05 |
| Joint objective | `circle_loss` in `src/model.py` | λ = 0.3 |

The encoders are `microsoft/deberta-v3-base` and `microsoft/deberta-v3-large`, with a maximum length of 96 tokens.
The default arguments in the code are the values of Table 3.

## 8. Sources of the baselines

The baselines were adapted to the 19-class single-label setting from the following public code. Their predictions are in
`results/nlpcc/predictions.npz`.

| Baseline | Source |
|---|---|
| BERT (BCE), SVM | [webis-de/acl22-identifying-the-human-values-behind-arguments](https://github.com/webis-de/acl22-identifying-the-human-values-behind-arguments) |
| su0315 | [su0315/SemEval23_Human_Values_Detection](https://github.com/su0315/SemEval23_Human_Values_Detection) |
| adam_smith | [danielschroter/human_value_detector](https://github.com/danielschroter/human_value_detector) |
| cocchieri | [alessiococchieri/human-values-detection](https://github.com/alessiococchieri/human-values-detection) |
| value_fulcra | [microsoft/ValueCompass](https://github.com/microsoft/ValueCompass) |
| veiledtee | [VeiledTee/SemEval-2023](https://github.com/VeiledTee/SemEval-2023) |

## License

See [LICENSE](LICENSE).
