# Comparative Analysis of Transformer Models for Explainable Indonesian Hate Speech Detection

This repository contains the code, datasets, training outputs, and LIME explanations used in the study:

**"Comparative Analysis of Transformer Models for Explainable Indonesian Hate Speech Detection"**

The study compares three Transformer-based models (IndoBERT, IndoBERTweet, and mBERT) for binary Indonesian hate speech detection and investigates their decision-making behavior using Local Interpretable Model-Agnostic Explanations (LIME).

All experiments are run under **two preprocessing configurations** — `full` and `minimal` — so that the effect of aggressive text cleaning can be measured as an ablation.

---

## Repository Structure

```
.
├── data_preprocessing.ipynb
├── cross_model_analysis.ipynb
├── Dataset/
│   ├── raw_dataset.csv
│   ├── new_kamusalay.csv
│   ├── full_preprocessed_dataset.csv
│   └── minimal_preprocessed_dataset.csv
├── Model Training/
│   ├── Full/     (IndoBERT, IndoBERTweet, mBERT)
│   └── Minimal/  (IndoBERT, IndoBERTweet, mBERT)
├── Training Results/
│   ├── Metrics/      (Full, Minimal)
│   └── Predictions/  (Full, Minimal)
└── LIME/
    ├── Metadata/           (Full, Minimal)
    └── Annotation Samples/
```

---

## Dataset

### `Dataset/raw_dataset.csv`
Original Indonesian hate speech dataset used in this study (13,169 tweets, multi-label annotations).

### `Dataset/new_kamusalay.csv`
Slang dictionary used for text normalization during preprocessing.

Both files are obtained from the previous study:

* [id-multi-label-hate-speech-and-abusive-language-detection](https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection)

Only the `Tweet` and `HS` columns are used, since this study addresses **binary** hate speech classification (Non-HS / HS).

---

## Data Preprocessing

### `data_preprocessing.ipynb`
Contains all preprocessing steps applied to the raw dataset. Cleaning is implemented as a single `clean_tweet()` function with toggleable flags, which produces the two dataset variants used in the experiments:

| Dataset | Steps applied |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `minimal_preprocessed_dataset.csv` | Case folding + removal of Twitter artifacts only (`USER`, `RT`, URLs, line breaks, escaped emoji codes). Hashtag, punctuation, numbers, and slang are **kept**. |
| `full_preprocessed_dataset.csv`    | All minimal steps + hashtag, number, and punctuation removal + slang normalization using `new_kamusalay.csv`. |

The **minimal** configuration is the primary configuration reported in the paper; the **full** configuration is used for the preprocessing ablation.

---

## Model Training

### `Model Training/Minimal/` and `Model Training/Full/`

| Notebook | Pre-trained checkpoint | Fine-tuned model |
| ---------------- | ------------------------------------ | ---------------------------------------------------------------------------------------- |
| `IndoBERT`       | `indobenchmark/indobert-base-p1`     | [`izeeek/indobert-finetuned-hs-minprep`](https://huggingface.co/izeeek/indobert-finetuned-hs-minprep) / [`-fullprep`](https://huggingface.co/izeeek/indobert-finetuned-hs-fullprep) |
| `IndoBERTweet`   | `indolem/indobertweet-base-uncased`  | [`izeeek/indobertweet-finetuned-hs-minprep`](https://huggingface.co/izeeek/indobertweet-finetuned-hs-minprep) / [`-fullprep`](https://huggingface.co/izeeek/indobertweet-finetuned-hs-fullprep) |
| `mBERT`          | `bert-base-multilingual-uncased`     | [`izeeek/mbert-finetuned-hs-minprep`](https://huggingface.co/izeeek/mbert-finetuned-hs-minprep) / [`-fullprep`](https://huggingface.co/izeeek/mbert-finetuned-hs-fullprep) |

All six notebooks use identical settings to ensure a fair comparison:

* Split: 80 / 10 / 10 (train / validation / test), stratified, `seed=42`
* Max sequence length: 128
* Learning rate: `1e-5`, batch size: 32, epochs: 5, weight decay: 0.01, warmup: 165 steps (10% of total)
* Best checkpoint selected by validation F1
* **Multi-seed evaluation** over seeds `42, 1, 123, 2024, 777` (95% confidence intervals)
* LIME applied to the entire test set, plus a **LIME stability check** (repeated runs, Jaccard overlap and Spearman correlation of the top-5 features)

Each notebook is self-contained: it trains the model, exports metrics and predictions, generates LIME explanations, and pushes the fine-tuned model to the Hugging Face Hub.

---

## Training Results

### `Training Results/Metrics/{Full,Minimal}/metrics_<model>_<config>.csv`
Per-seed test-set performance for each model and preprocessing configuration.

| Column | Description |
| ----------- | ------------------------------------- |
| `seed`      | Random seed of the training run       |
| `accuracy`  | Test accuracy                         |
| `precision` | Precision for the HS class            |
| `recall`    | Recall for the HS class               |
| `f1`        | F1-score for the HS class             |

### `Training Results/Predictions/{Full,Minimal}/preds_<model>_<config>_seed42.npy`
Canonical-seed (42) test-set predictions, saved as NumPy arrays and used for the paired McNemar tests.

---

## Cross-Model Analysis

### `cross_model_analysis.ipynb`
Aggregates the outputs above and produces the statistical results reported in the paper:

* Performance comparison table — mean with 95% confidence interval across the five seeds
* **McNemar's test** on canonical-seed predictions (pairwise, per configuration)
* **Wilcoxon signed-rank test** on F1 across seeds (pairwise, per configuration)
* Preprocessing ablation (full vs. minimal)
* Merging of LIME outputs with the five hate speech category labels
* Stratified random sampling of the qualitative LIME samples and generation of the blinded annotation sheet

---

## LIME Explanations

### `LIME/Metadata/{Full,Minimal}/lime_metadata_<model>_<config>.csv`
LIME explanations for every test-set prediction of each model, under each preprocessing configuration. These files are the basis of the interpretability analysis reported in the paper.

| Column | Description |
| -------------- | ----------------------------------------------------------------- |
| `tweet`        | Preprocessed tweet text                                           |
| `true_label`   | Ground-truth label (0 = Non-HS, 1 = HS)                           |
| `prediction`   | Model prediction                                                  |
| `case`         | Prediction outcome: `TP`, `TN`, `FP`, or `FN`                     |
| `explanation`  | Top 5 LIME features with their importance weights                 |

---

## Manually Inspected Samples

### `LIME/Annotation Samples/`

The qualitative LIME analysis uses **75 tweets** — 15 per category, across the five hate speech categories (`HS_Religion`, `HS_Race`, `HS_Physical`, `HS_Gender`, `HS_Other`) — sampled from tweets that are true positives (`TP`) for **all three models**. Each tweet appears three times, once per model (IndoBERT, IndoBERTweet, mBERT), giving **225 rows**.

| File | Description |
| --------------------------------- | ----------------------------------------------------------------------------- |
| `annotation_samples_sorted.csv`   | Annotation sheet (before coding)                                              |
| `annotation_samples_coded.csv`    | Final sheet after manual annotation of model behavior                         |

Both files use `;` as the delimiter.

| Column | Description |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| `tweet`                | Preprocessed tweet text                                                                                     |
| `true_label`           | Ground-truth label                                                                                          |
| `prediction`           | Model prediction                                                                                            |
| `case`                 | Prediction outcome (all `TP` in this subset)                                                                |
| `explanation`          | Top 5 LIME features and their importance scores                                                             |
| `HS_Religion` … `HS_Other` | Original category labels of the tweet                                                                   |
| `model`                | Model name                                                                                                  |
| `category`             | Category the tweet was sampled under                                                                        |
| `pattern`              | Manually identified reasoning pattern: `Explicit insult`, `Neutral token distraction`, `Entity focus`, or `Aggressive verb` |
| `hate_signal_rank`     | Rank (1–5) of the first hate-signaling token in the top-5 LIME features, or `none` if absent                 |
| `negative_hate_signal` | Whether a hate-signaling token received a negative LIME weight (`yes` / `no`)                                |

---

## Notes on Reproduction

The notebooks were run on Google Colab and read/write files by **flat filename** (e.g. `minimal_preprocessed_dataset.csv`, `metrics_indobert_minimal.csv`). The folders in this repository are for organization only — place the required files in the working directory, or adjust the paths, before running a notebook.

Required packages are installed in the first cell of each training notebook:

```
transformers, datasets==2.16.0, torch, scikit-learn, lime, numpy==1.26.4, statsmodels, scipy
```
