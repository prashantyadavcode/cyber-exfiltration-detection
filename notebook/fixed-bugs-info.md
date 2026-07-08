# Fixed Bugs — Notebook Changes

File: `Added_Bert,LSTM_latency.ipynb`  
Author: **Prashant**

---

## Critical

### 1. ts NameError crash
- **Problem:** `ts` was commented out but still used when saving the scaler → `NameError` at runtime.
- **Fix:** Uncommented `ts = time.strftime(...)` and save to `models_comb_sa/scaler_{ts}.pkl`.
- **Cell:** classical models save loop
\
### 2. Ensemble scaler mismatch
- **Problem:** LightGBM used `bert_scaler.inverse_transform()` then `lgbm_scaler.transform()`, which caused silent bias.
- **Fix:** Scale raw test/val features directly: `lgbm_scaler.transform(X_te[LGBM_FEATURES].values)`.
- **Cell:** Ensemble

---

## High

### 3. Early stopping (BERT & ResidualMLP)
- **Problem:** Models trained for all epochs even when validation loss stopped improving → overfitting risk.
- **Fix:** Early stopping with `patience=3` on validation loss.
- **Cells:** Tabular-BERT, ResidualMLP

### 4. Nine new features for BERT / ResidualMLP
- **Problem:** Only 30 base features were used; behavioral signals were ignored → lower recall.
- **Fix:** Added 9 behavioral features (39 total), including `location_anomaly_score` in `q`.
- **Cells:** `q` feature list, BERT, ResidualMLP

### 5. cv_eval_model numpy .iloc crash
- **Problem:** `X.iloc` / `y.iloc` fails when inputs are numpy arrays.
- **Fix:** Use `.iloc` for pandas; use array indexing for numpy.
- **Cell:** `cv_eval_model`

---

## Medium

### 6. Deterministic noise seed
- **Problem:** `np.random.normal()` without a fixed seed → non-reproducible labeling noise.
- **Fix:** `np.random.default_rng(RANDOM_SEED + …)` in `periodic_update` and `adaptive_labeling`.
- **Cell:** Labeling / adaptive labeling

### 7. BiLSTM replaced with ResidualMLP
- **Problem:** BiLSTM was a poor fit for flat tabular data.
- **Fix:** ResidualMLP (stacked residual blocks on 39 features). Artifacts: `ResidualMLP_*`.
- **Cell:** ResidualMLP (formerly LSTM cell)

### 8. Ensemble weights learned from validation
- **Problem:** Fixed weights (0.50 / 0.25 / 0.25) were not tuned to the data.
- **Fix:** `scipy.optimize.minimize` on validation F1 to learn LGBM / BERT / MLP weights.
- **Cell:** Ensemble

### 9. Consistent class weight formula
- **Problem:** BERT/MLP used manual `1/count` weights; LightGBM used `compute_class_weight('balanced')`.
- **Fix:** All deep models now use `sklearn.utils.class_weight.compute_class_weight('balanced', …)`.
- **Cells:** Tabular-BERT, ResidualMLP

---