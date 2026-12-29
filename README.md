# CIRCLE: A Circumplex-Aware Contrastive Learning Framework

Code and data to reproduce the experimental results of the paper. Every result table is recomputed from
the released model outputs and checked cell by cell against the paper.

This repository supports **reproduction of the reported results by evaluation**. It does not cover
retraining: a retrained model may differ from the released one because of hardware and library differences.

## 1. Quick start

```bash
pip install -r requirements.txt
python reproduce.py              # all result tables, compared with the paper
python reproduce.py --table 9    # one table
python reproduce.py --figures    # Figures 7-10, written to figures/
```

No GPU, no checkpoint and no training are needed. The full run takes a few seconds and ends with

```
528/528 table cells identical to the paper
```

## 2. What is reproduced

| Paper | Content | Input |
|---|---|---|
| Table 2, Figure 7 | Dataset statistics, label distribution | `data/` |
| Table 4 | Joint vs. two-stage training | `results/nlpcc/predictions.npz` |
| Tables 5, 6 | Comparison with the baselines and significance tests | `results/nlpcc/predictions.npz` |
| Tables 7, 8 | Frequency groups and per-value F1 | `results/nlpcc/predictions.npz` |
| Table 9 | Ablation | `results/nlpcc/predictions.npz` |
| Tables 10, 11, Figure 8 | Error structure on the value circle | `results/nlpcc/predictions.npz` |
| Table 12 | Circular order of the learned representations | `results/nlpcc/embeddings_{base,large}.npz` |
| Table 13, Figures 9, 10 | Representations before, during and after training | `results/nlpcc/stages_*.npz` |
| Table 14 | Statistics of the two additional datasets | `results/{fulcra,semeval}/labels.npz` |
| Table 15 | FULCRA | `results/fulcra/predictions.npz` |
| Table 16 | SemEval-2023 Task 4 | `results/semeval/predictions.npz` |
| Text | *p*-values and percentages reported only in the text | printed after the tables |

Tables 2 and 14 are printed for reading; the 12 other result tables are compared automatically with
`paper_tables.json`, which holds the numbers of the paper.

Predictions have shape `(seeds, instances)`, with seeds in the order 42, 1, 2, 3, 4. Baselines without
random initialization have a single row. Labels are the integers 0-18 in the order of `CIRCULAR_ORDER` in `src/values.py`.

## 3. From the checkpoints to the predictions (optional)

The predictions of the NLPCC models can be recomputed from their checkpoints:

```bash
python infer.py --checkpoints checkpoints                      # all models that are present
python infer.py --checkpoints checkpoints --model circle_base  # one model
```

Place the files as `checkpoints/<model>/seed_<seed>.pt`. The script reports, for each checkpoint, how many of
the 514 predictions equal the released ones.

The checkpoints (18 models, 5 seeds each, about 83 GB) are on
[Google Drive](https://drive.google.com/drive/folders/1QXpZ5klkjRIs36hlMlkCo5Pwp7ZQAtn6), one folder per model, so a single model can be
downloaded on its own. `HOW_TO_PLACE.md` in the same folder lists which table each model belongs to.

## 4. Layout

```
reproduce.py        all tables and in-text numbers
infer.py            predictions from checkpoints
paper_tables.json   numbers reported in the paper
data/               training (3,520) and evaluation (514) instances
results/            released model outputs
src/                value circle, model definition, figures
baselines/          code of the compared systems
```

The classifier reads only the field `Consistent Value Response`, the only text available at test time.
