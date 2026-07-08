# Full-Scale Evaluation Report (11.2M Corpus)

**Source notebook:** `final-evaluation-nb/Evaluated_FullScale_Inference_11_2M.ipynb`  
**Date evaluated:** July 2026  
**Platform:** Google Colab (CUDA GPU)

---

## Executive Summary

This pipeline processed **11,201,000** log rows end-to-end:

1. Labeled raw features from Google Drive (`final_processed_df0.csv`)
2. Trained **Tabular-BERT**, **ResidualMLP**, and **LightGBM** on the **full corpus** (no 200k subsampling)
3. Built a **learned-weight ensemble** (LGBM + BERT + MLP)
4. Scored all **11.2M rows** via chunked inference

**Best malicious recall on test set:** Ensemble **98.15%**  
**Best malicious F1 on test set:** Tabular-BERT **0.9555**  
**Fastest inference:** LightGBM **0.0043 ms/sample**

---

## Dataset

| Item | Value |
|------|-------|
| Raw input | `/content/drive/MyDrive/final_processed_df0.csv` |
| Raw shape | 11,201,000 rows × 53 columns |
| Labeled cache | `/content/df_labeled_optimized.csv` |
| Model-ready `z` | 11,201,000 rows × **40 columns** (39 features + `label`) |
| Benign (label=0) | 79.52% (8,906,949 rows) |
| Malicious (label=1) | 20.48% (2,294,051 rows) |

### Feature sets

| Set | Count | Used by |
|-----|-------|---------|
| Base features | 30 | LightGBM |
| Behavioral extras | 9 | BERT, ResidualMLP |
| **Total model features** | **39** | BERT, MLP |
| Label | 1 | Target only |

*The 9 behavioral features were added later for BERT and MLP. LightGBM stayed on the original 30 — it was already fast and strong on those, and the mismatch gives the ensemble a bit more diversity.*

---

## Environment & Configuration

| Setting | Value |
|---------|-------|
| Device | CUDA (GPU) |
| Training split | 60% train / 20% val / 20% test (stratified) |
| Test set size | **2,240,200 rows** |
| Inference chunk size | 1,000,000 rows |
| Torch batch size | 8,192 |
| Random seed | 42 |

---

## Pipeline Overview

```
final_processed_df0.csv (53 cols)
        │
        ▼  Section 0: Adaptive labeling
df_labeled_optimized.csv (39 features + label)
        │
        ▼  Build z (dtype optimization)
        │
        ├── Section 1: Tabular-BERT  (39 features)
        ├── Section 2: ResidualMLP   (39 features)
        └── Section 3: LightGBM      (30 features)
        │
        ▼  Section 4: Ensemble (val-learned weights)
        │
        ▼  Section 5: Chunked inference (11.2M rows)
predictions_all_11M.parquet
```

---

## Section 0 — Labeling

**Purpose:** Assign binary `label` (0=benign, 1=malicious) to every row using rules + Isolation Forest anomaly scoring.

### Labeling results

| Metric | Value |
|--------|-------|
| Rows processed | 11,201,000 |
| Invalid timestamps dropped | 0 |
| Malicious rate after labeling | **20.48%** |
| Contamination (Isolation Forest) | 0.03 |
| Static threshold | 4753.88 |
| Blend ratio | 0.70 |

### Rule hit counts (rows can match multiple rules)

| Rule | Hits | % of corpus |
|------|------|-------------|
| regex | 1,405,265 | 12.55% |
| critical | 1,644,538 | 14.68% |
| moderate | 32 | 0.00% |
| anomaly | 11,402 | 0.10% |
| post_put | 10,528 | 0.09% |
| status404 | 6 | 0.00% |

**Output:** `df_labeled_optimized.csv` saved to `/content/`

---

## Section 1 — Tabular-BERT

**Architecture:** Transformer treating each of 39 features as a token  
**Training:** 15 epochs (completed all 15; best val loss at epoch 15)  
**Threshold (val F1):** 0.783

### Test-set metrics (2,240,200 rows)

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9952** |
| PR-AUC | **0.9768** |
| Average Precision | 0.9767 |
| Accuracy | 98.13% |
| Malicious Precision | 0.9331 |
| Malicious Recall | **0.9789** |
| Malicious F1 | **0.9555** |

### Latency (test set)

| Metric | Value |
|--------|-------|
| Total inference time | 86.04 s |
| Per-sample latency | **0.0384 ms** |
| Throughput | 26,037 samples/sec |

### Confusion matrix (test set)

|  | Pred Benign | Pred Malicious |
|--|-------------|----------------|
| **True Benign** | 1,749,147 (TN) | 32,243 (FP) |
| **True Malicious** | 9,681 (FN) | 449,129 (TP) |

![Tabular-BERT ROC, PR, and Confusion Matrix](images/bert_roc_pr_cm.png)

---

## Section 2 — ResidualMLP

**Architecture:** Stacked residual MLP blocks on 39 features  
**Training:** Early stopped at epoch 4 (patience=3)  
**Threshold (val F1):** 0.728

### Test-set metrics

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9952** |
| PR-AUC | **0.9765** |
| Average Precision | 0.9765 |
| Accuracy | 98.12% |
| Malicious Precision | 0.9326 |
| Malicious Recall | **0.9791** |
| Malicious F1 | **0.9553** |

### Latency (test set)

| Metric | Value |
|--------|-------|
| Total inference time | 40.15 s |
| Per-sample latency | **0.0179 ms** |
| Throughput | 55,790 samples/sec |

### Confusion matrix (test set)

|  | Pred Benign | Pred Malicious |
|--|-------------|----------------|
| **True Benign** | 1,748,969 (TN) | 32,421 (FP) |
| **True Malicious** | 9,589 (FN) | 449,221 (TP) |

![ResidualMLP ROC, PR, and Confusion Matrix](images/mlp_roc_pr_cm.png)

---

## Section 3 — LightGBM

**Features:** 30 base tabular features only  
**Training:** 500 estimators (best iteration: 500)  
**Threshold (val F1):** 0.059

### Test-set metrics

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9927** |
| PR-AUC | **0.9655** |
| Average Precision | 0.9655 |
| Accuracy | 97.25% |
| Malicious Precision | 0.9168 |
| Malicious Recall | 0.9519 |
| Malicious F1 | **0.9340** |

### Latency (test set)

| Metric | Value |
|--------|-------|
| Total inference time | 9.69 s |
| Per-sample latency | **0.0043 ms** |
| Throughput | **231,107 samples/sec** |

### Confusion matrix (test set)

|  | Pred Benign | Pred Malicious |
|--|-------------|----------------|
| **True Benign** | 1,741,843 (TN) | 39,547 (FP) |
| **True Malicious** | 22,069 (FN) | 436,741 (TP) |

![LightGBM ROC, PR, and Confusion Matrix](images/lgbm_roc_pr_cm.png)

---

## Section 4 — Ensemble

**Formula:** `ens_proba = W_LGBM × p_lgbm + W_BERT × p_bert + W_MLP × p_mlp`  
**Weights learned on validation F1:**

| Model | Weight |
|-------|--------|
| LightGBM | 0.333 |
| Tabular-BERT | 0.333 |
| ResidualMLP | 0.333 |

**Ensemble threshold (val F1):** 0.481  
**Combine latency:** 0.000002 ms/sample (probability blending only)

### Test-set metrics (2,240,200 rows, all models aligned)

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9942** |
| PR-AUC | **0.9711** |
| Average Precision | 0.9711 |
| Accuracy | 98.11% |
| Malicious Precision | 0.9299 |
| Malicious Recall | **0.9815** |
| Malicious F1 | **0.9550** |

### Confusion matrix (test set)

|  | Pred Benign | Pred Malicious |
|--|-------------|----------------|
| **True Benign** | 1,747,544 (TN) | 33,846 (FP) |
| **True Malicious** | 8,488 (FN) | 450,322 (TP) |

![Ensemble ROC, PR, and Confusion Matrix](images/ensemble_roc_pr_cm.png)

---

## Master Comparison Dashboard

Side-by-side comparison of all four models on the **same test set**.

### Summary table

| Model | ROC-AUC | PR-AUC | Mal-F1 | Mal-Recall | Mal-Precision | Threshold | Latency (ms) |
|-------|---------|--------|--------|------------|---------------|-----------|--------------|
| LightGBM | 0.9927 | 0.9655 | 0.9340 | 0.9519 | 0.9168 | 0.0591 | **0.0043** |
| Tabular-BERT | **0.9952** | **0.9768** | **0.9555** | 0.9789 | 0.9331 | 0.7833 | 0.0384 |
| ResidualMLP | **0.9952** | 0.9765 | 0.9553 | **0.9791** | 0.9326 | 0.7276 | 0.0179 |
| **Ensemble** | 0.9942 | 0.9711 | 0.9550 | **0.9815** | 0.9299 | 0.4808 | ~0.0000 |

**Saved to:** `/content/full_dataset_predictions/model_comparison_full_corpus.csv`

### Confusion matrices — all models (test set)

![Dashboard: 2×2 Confusion Matrices for LightGBM, BERT, MLP, Ensemble](images/dashboard_confusion_matrices_2x2.png)

### ROC & PR curves — overlay

![Dashboard: ROC and PR curves for all models](images/dashboard_roc_pr_overlay.png)

### Latency comparison

![Dashboard: Per-sample inference latency bar chart](images/dashboard_latency_bar.png)

---

## Section 5 — Full Corpus Scoring (11.2M)

**Purpose:** Score every row in the dataset (not just the test split) and measure production-scale ensemble performance.

### Chunked inference

| Metric | Value |
|--------|-------|
| Chunk size | 1,000,000 rows |
| Total shards | 12 (11 × 1M + 1 × 201k) |
| Rows processed | **11,201,000** |
| Predicted malicious | 2,418,540 (21.59%) |
| True malicious (labeled) | 2,294,051 (20.48%) |

### Full corpus ensemble metrics (all 11.2M rows)

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9944** |
| PR-AUC | **0.9721** |
| Accuracy | 98.12% |
| Malicious Precision | 0.9307 |
| Malicious Recall | **0.9812** |
| Malicious F1 | **0.9553** |

### Confusion matrix (full 11.2M corpus — ensemble only)

|  | Pred Benign | Pred Malicious |
|--|-------------|----------------|
| **True Benign** | 8,739,498 (TN) | 167,451 (FP) |
| **True Malicious** | 43,128 (FN) | 2,250,923 (TP) |

![Full 11.2M Corpus Ensemble Confusion Matrix](images/corpus_ensemble_confusion_matrix.png)

**Merged output:** `/content/full_dataset_predictions/predictions_all_11M.parquet` (11,201,000 rows × 6 columns)

Prediction columns: `ens_proba`, `ens_pred`, `lgbm_proba`, `bert_proba`, `mlp_proba`, `label`

---

## Latency Summary

| Model | Per-sample (ms) | Throughput (samples/sec) | Notes |
|-------|-----------------|--------------------------|-------|
| LightGBM | **0.0043** | **231,107** | Fastest; 30 features |
| ResidualMLP | 0.0179 | 55,790 | 4.2× slower than LGBM |
| Tabular-BERT | 0.0384 | 26,037 | Slowest deep model |
| Ensemble blend | ~0.0000 | N/A | Only weighted sum of probabilities |

*Latency measured on the 2.24M-row test set during training cells.*

---

## Saved Artifacts

| Artifact | Path |
|----------|------|
| Tabular-BERT model | `models_comb_sa/TabularBERT_model.pt` |
| ResidualMLP model | `models_comb_sa/ResidualMLP_model.pt` |
| LightGBM calibrator | `models_comb_sa/LightGBM_200k_calibrated.pkl` |
| Ensemble metadata | `models_comb_sa/ensemble_meta.pkl` |
| Labeled cache | `df_labeled_optimized.csv` |
| Comparison CSV | `full_dataset_predictions/model_comparison_full_corpus.csv` |
| Full predictions | `full_dataset_predictions/predictions_all_11M.parquet` |
| Prediction shards | `full_dataset_predictions/pred_shard_*.parquet` |

---

## Key Findings

1. **Full-corpus training succeeded** on 11.2M rows with ~20.5% malicious class.
2. **Deep models (BERT, MLP)** achieved the highest ROC-AUC (0.9952) and malicious F1 (~0.955).
3. **LightGBM** is dramatically faster (0.0043 ms/sample) but slightly lower recall (95.19% vs ~98%).
4. **Ensemble** achieved the **highest malicious recall** on both test set (98.15%) and full corpus (98.12%) by blending all three models with equal weights.
5. **False negatives are low** across all models: Ensemble missed only **8,488** malicious rows on test set and **43,128** on the full corpus.
6. **Chunked inference** processed all 11.2M rows in ~12 shards without row-count mismatch.

---

## Glossary

| Term | Meaning |
|------|---------|
| **Corpus** | The entire 11.2M-row dataset |
| **Test set** | 20% holdout (~2.24M rows) used for model evaluation during training |
| **Corpus metrics** | Ensemble performance measured on all 11.2M scored rows |
| **TN / FP / FN / TP** | True Negative / False Positive / False Negative / True Positive |
| **Mal-F1** | F1-score for the malicious (positive) class |
| **Threshold** | Probability cutoff above which a row is classified as malicious |
| **Chunked inference** | Scoring the file in batches (1M rows) to limit RAM usage |
