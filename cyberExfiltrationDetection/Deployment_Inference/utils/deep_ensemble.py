"""BERT + ResidualMLP + LightGBM_200k ensemble used by Streamlit Ensemble mode.

Artifacts expected under the model directory (same names as notebook/models_comb_sa):
  TabularBERT_*.{pt,pkl}, ResidualMLP_*.{pt,pkl}, LightGBM_200k_*.pkl, ensemble_meta.pkl
"""
from __future__ import annotations

import os

# Avoid OpenMP / libomp clashes between PyTorch and LightGBM/sklearn on macOS.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

REQUIRED_FILES = (
    "TabularBERT_model.pt",
    "TabularBERT_scaler.pkl",
    "TabularBERT_feature_names.pkl",
    "ResidualMLP_model.pt",
    "ResidualMLP_scaler.pkl",
    "ResidualMLP_feature_names.pkl",
    "LightGBM_200k_calibrated.pkl",
    "LightGBM_200k_scaler.pkl",
    "LightGBM_200k_feature_names.pkl",
    "ensemble_meta.pkl",
)

_torch = None
_nn = None
_TabularBERT = None
_ResidualMLP = None


def _ensure_torch():
    """Lazy-import torch after sklearn/LightGBM pickles are safe to load."""
    global _torch, _nn, _TabularBERT, _ResidualMLP
    if _torch is not None:
        return _torch, _nn, _TabularBERT, _ResidualMLP
    import torch
    import torch.nn as nn

    class TabularBERT(nn.Module):
        def __init__(self, n_features=39, d_model=128, n_heads=8, n_layers=3, dropout=0.1, n_classes=2):
            super().__init__()
            self.feat_embed = nn.Linear(1, d_model)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos_embed = nn.Parameter(torch.zeros(1, n_features + 1, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(d_model, n_classes)

        def forward(self, x):
            B = x.size(0)
            x = self.feat_embed(x.unsqueeze(-1))
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = x + self.pos_embed
            x = self.dropout(x)
            x = self.transformer(x)
            x = self.norm(x)
            return self.head(x[:, 0, :])

    class ResidualBlock(nn.Module):
        def __init__(self, dim, dropout=0.3):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
            )
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            return self.norm(x + self.net(x))

    class ResidualMLP(nn.Module):
        def __init__(self, n_features=39, hidden=128, n_blocks=3, dropout=0.3, n_classes=2):
            super().__init__()
            self.input = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.blocks = nn.ModuleList([ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
            self.head = nn.Linear(hidden, n_classes)

        def forward(self, x):
            x = self.input(x)
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    _torch = torch
    _nn = nn
    _TabularBERT = TabularBERT
    _ResidualMLP = ResidualMLP
    return _torch, _nn, _TabularBERT, _ResidualMLP


def deep_ensemble_available(model_dir: str | Path) -> bool:
    mdir = Path(model_dir)
    return mdir.is_dir() and all((mdir / f).exists() for f in REQUIRED_FILES)


def _device():
    torch, _, _, _ = _ensure_torch()
    # Prefer CPU for local Streamlit stability on macOS (MPS can be flaky).
    # Set DEEP_ENSEMBLE_DEVICE=mps|cuda to override.
    pref = (os.environ.get("DEEP_ENSEMBLE_DEVICE") or "cpu").strip().lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _align_features(df: pd.DataFrame, feature_list: Sequence[str]) -> np.ndarray:
    x = df.reindex(columns=list(feature_list), fill_value=0.0)
    return x.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)


def _torch_proba(model, x_scaled: np.ndarray, device, batch_size: int = 4096) -> np.ndarray:
    torch, _, _, _ = _ensure_torch()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_scaled), batch_size):
            xb = torch.tensor(x_scaled[i : i + batch_size], dtype=torch.float32, device=device)
            logits = model(xb)
            out.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


@lru_cache(maxsize=4)
def _load_pack(model_dir_abs: str) -> Dict[str, Any]:
    mdir = Path(model_dir_abs)

    # Load sklearn/LightGBM pickles BEFORE importing/initializing torch nets.
    bert_feats = list(joblib.load(mdir / "TabularBERT_feature_names.pkl"))
    mlp_feats = list(joblib.load(mdir / "ResidualMLP_feature_names.pkl"))
    lgbm_feats = list(joblib.load(mdir / "LightGBM_200k_feature_names.pkl"))
    bert_scaler = joblib.load(mdir / "TabularBERT_scaler.pkl")
    mlp_scaler = joblib.load(mdir / "ResidualMLP_scaler.pkl")
    lgbm_scaler = joblib.load(mdir / "LightGBM_200k_scaler.pkl")
    lgbm_cal = joblib.load(mdir / "LightGBM_200k_calibrated.pkl")
    ens_meta = joblib.load(mdir / "ensemble_meta.pkl")

    torch, _, TabularBERT, ResidualMLP = _ensure_torch()
    device = _device()
    n_bert = len(bert_feats)
    n_mlp = len(mlp_feats)

    model_bert = TabularBERT(n_features=n_bert, d_model=128, n_heads=8, n_layers=3).to(device)
    model_bert.load_state_dict(torch.load(mdir / "TabularBERT_model.pt", map_location=device, weights_only=True))
    model_bert.eval()

    model_mlp = ResidualMLP(n_features=n_mlp, hidden=128, n_blocks=3).to(device)
    model_mlp.load_state_dict(torch.load(mdir / "ResidualMLP_model.pt", map_location=device, weights_only=True))
    model_mlp.eval()

    weights = ens_meta.get("weights", {}) if isinstance(ens_meta, dict) else {}
    w_lgbm = float(weights.get("LightGBM", 1.0 / 3.0))
    w_bert = float(weights.get("BERT", 1.0 / 3.0))
    w_mlp = float(weights.get("ResidualMLP", 1.0 / 3.0))
    opt_thr = float(ens_meta.get("opt_threshold", 0.5)) if isinstance(ens_meta, dict) else 0.5

    return {
        "device": device,
        "bert_feats": bert_feats,
        "mlp_feats": mlp_feats,
        "lgbm_feats": lgbm_feats,
        "bert_scaler": bert_scaler,
        "mlp_scaler": mlp_scaler,
        "lgbm_scaler": lgbm_scaler,
        "lgbm_cal": lgbm_cal,
        "model_bert": model_bert,
        "model_mlp": model_mlp,
        "w_lgbm": w_lgbm,
        "w_bert": w_bert,
        "w_mlp": w_mlp,
        "opt_thr": opt_thr,
    }


def predict_deep_ensemble(
    X: pd.DataFrame,
    model_dir: str | Path,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, float, str, str, Dict[str, np.ndarray]]:
    """Return (ens_proba, threshold, used_model_name, prob_source, parts)."""
    pack = _load_pack(str(Path(model_dir).resolve()))
    x39_bert = _align_features(X, pack["bert_feats"])
    x39_mlp = _align_features(X, pack["mlp_feats"])
    x30 = _align_features(X, pack["lgbm_feats"])

    p_bert = _torch_proba(
        pack["model_bert"],
        pack["bert_scaler"].transform(x39_bert).astype(np.float32),
        pack["device"],
        batch_size=batch_size,
    )
    p_mlp = _torch_proba(
        pack["model_mlp"],
        pack["mlp_scaler"].transform(x39_mlp).astype(np.float32),
        pack["device"],
        batch_size=batch_size,
    )
    p_lgbm = np.asarray(
        pack["lgbm_cal"].predict_proba(pack["lgbm_scaler"].transform(x30).astype(np.float32))[:, 1],
        dtype=float,
    )

    p_ens = pack["w_lgbm"] * p_lgbm + pack["w_bert"] * p_bert + pack["w_mlp"] * p_mlp
    p_ens = np.clip(np.asarray(p_ens, dtype=float), 0.0, 1.0)
    return (
        p_ens,
        float(pack["opt_thr"]),
        "Ensemble(BERT+ResidualMLP+LightGBM)",
        "Weighted ensemble (ensemble_meta.pkl)",
        {"lgbm_proba": p_lgbm, "bert_proba": p_bert, "mlp_proba": p_mlp},
    )


def predict_single_deep_model(
    X: pd.DataFrame,
    model_dir: str | Path,
    which: str,
    batch_size: int = 4096,
) -> Tuple[Optional[np.ndarray], Optional[float], str, str]:
    """Score one deep model: TabularBERT | ResidualMLP | LightGBM_200k."""
    mdir = Path(model_dir)
    which_l = which.strip().lower()
    if which_l in ("lightgbm", "lightgbm_200k", "lgbm_200k", "lightgbm 200k"):
        cal_path = mdir / "LightGBM_200k_calibrated.pkl"
        scaler_path = mdir / "LightGBM_200k_scaler.pkl"
        feats_path = mdir / "LightGBM_200k_feature_names.pkl"
        thr_path = mdir / "LightGBM_200k_threshold.pkl"
        if not (cal_path.exists() and scaler_path.exists() and feats_path.exists()):
            return None, None, which, "missing LightGBM_200k artifacts"
        cal = joblib.load(cal_path)
        scaler = joblib.load(scaler_path)
        feats = list(joblib.load(feats_path))
        x = _align_features(X, feats)
        p = np.asarray(cal.predict_proba(scaler.transform(x).astype(np.float32))[:, 1], dtype=float)
        thr = float(joblib.load(thr_path)) if thr_path.exists() else None
        # UI name is LightGBM; artifacts remain LightGBM_200k_*
        return np.clip(p, 0.0, 1.0), thr, "LightGBM", "LightGBM (LightGBM_200k) calibrated probability"

    if not deep_ensemble_available(mdir):
        return None, None, which, "missing deep artifacts"
    pack = _load_pack(str(mdir.resolve()))

    if which_l in ("tabularbert", "bert"):
        x = _align_features(X, pack["bert_feats"])
        p = _torch_proba(
            pack["model_bert"],
            pack["bert_scaler"].transform(x).astype(np.float32),
            pack["device"],
            batch_size=batch_size,
        )
        thr = float(joblib.load(mdir / "TabularBERT_threshold.pkl"))
        return np.clip(p, 0.0, 1.0), thr, "TabularBERT", "TabularBERT probability"

    if which_l in ("residualmlp", "mlp"):
        x = _align_features(X, pack["mlp_feats"])
        p = _torch_proba(
            pack["model_mlp"],
            pack["mlp_scaler"].transform(x).astype(np.float32),
            pack["device"],
            batch_size=batch_size,
        )
        thr = float(joblib.load(mdir / "ResidualMLP_threshold.pkl"))
        return np.clip(p, 0.0, 1.0), thr, "ResidualMLP", "ResidualMLP probability"

    return None, None, which, "unknown deep model"
