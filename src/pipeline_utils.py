"""
pipeline_utils.py
Shared fold-contained preprocessing, derived clinical features, PyTorch BatchNorm+Dropout MLP,
and bootstrap/calibration metric helpers for COPD screening (T1) and GOLD grading (T2/T3).
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score,
    brier_score_loss, accuracy_score, cohen_kappa_score, recall_score, confusion_matrix
)
from sklearn.calibration import IsotonicRegression, calibration_curve


NUM_CANDIDATES = ["age", "bmi", "pack_years", "fvc_pct_pred", "fev1_L", "fvc_L", "fev1_fvc_ratio", "fev1_pct_pred"]
CAT_CANDIDATES = ["female", "smoking_status", "current_smoker", "ever_smoker", "cough", "phlegm", "wheeze", "dyspnoea", "prior_bronch_emph"]


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fits medians/modes strictly on training folds, adds missing indicators and derived clinical features."""

    def __init__(self, scale: bool = False):
        self.scale = scale

    def fit(self, X: pd.DataFrame, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.input_cols_ = list(df.columns)
        self.num_cols_ = [c for c in self.input_cols_ if c in NUM_CANDIDATES]
        self.cat_cols_ = [c for c in self.input_cols_ if c in CAT_CANDIDATES]

        self.medians_ = {}
        for c in self.num_cols_:
            med = df[c].median()
            self.medians_[c] = float(med) if pd.notna(med) else 0.0

        self.modes_ = {}
        for c in self.cat_cols_:
            md = df[c].mode(dropna=True)
            self.modes_[c] = float(md.iloc[0]) if len(md) > 0 else 0.0

        self.miss_indicator_cols_ = [c for c in ["bmi", "smoking_status", "pack_years", "cough", "phlegm", "wheeze", "dyspnoea"] if c in self.input_cols_]

        transformed = self._transform_df(df)
        self.feature_names_out_ = list(transformed.columns)
        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(transformed.values.astype(float))
        else:
            self.scaler_ = None
        return self

    def _transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.num_cols_:
            out[c] = df[c].astype(float).fillna(self.medians_[c])
        for c in self.cat_cols_:
            out[c] = df[c].astype(float).fillna(self.modes_[c])
        for c in self.miss_indicator_cols_:
            out[f"{c}_missing"] = df[c].isna().astype(float)

        # Derived clinical features (only from available columns)
        if "bmi" in out.columns:
            b = out["bmi"].values
            out["bmi_cat"] = np.where(b < 18.5, 0.0, np.where(b < 25.0, 1.0, np.where(b < 30.0, 2.0, 3.0)))
        sym_cols = [c for c in ["cough", "phlegm", "wheeze", "dyspnoea"] if c in out.columns]
        if sym_cols:
            out["symptom_score"] = out[sym_cols].sum(axis=1)
        if "age" in out.columns and "pack_years" in out.columns:
            out["age_x_packyears"] = out["age"] * out["pack_years"]
        if "age" in out.columns and "current_smoker" in out.columns:
            out["age_x_smoker"] = out["age"] * out["current_smoker"]
        return out

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.input_cols_)
        tdf = self._transform_df(df)
        vals = tdf[self.feature_names_out_].values.astype(np.float32)
        if self.scaler_ is not None:
            vals = self.scaler_.transform(vals).astype(np.float32)
        return vals

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


class _PyTorchMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, n_layers: int, hidden_dim: int, dropout: float):
        super().__init__()
        layers = []
        curr = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(curr, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            curr = hidden_dim
        layers.append(nn.Linear(curr, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """PyTorch 2-3 hidden layer MLP with BatchNorm1d, Dropout, class weighting, and early stopping."""
    _estimator_type = "classifier"

    def __init__(
        self,
        n_layers: int = 2,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        max_epochs: int = 80,
        patience: int = 10,
        batch_size: int = 128,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        n_classes = len(self.classes_)
        y_map = np.searchsorted(self.classes_, y_raw)

        # Validation split inside training fold for early stopping
        val_size = 0.15 if len(y_map) >= 40 else 0.2
        if np.min(np.bincount(y_map)) >= 2:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=self.random_state)
            tr_i, va_i = next(sss.split(X_arr, y_map))
        else:
            tr_i = np.arange(len(y_map))
            va_i = np.arange(len(y_map))

        X_tr, y_tr = torch.tensor(X_arr[tr_i]), torch.tensor(y_map[tr_i], dtype=torch.long)
        X_va, y_va = torch.tensor(X_arr[va_i]), torch.tensor(y_map[va_i], dtype=torch.long)

        self.model_ = _PyTorchMLP(X_arr.shape[1], n_classes, self.n_layers, self.hidden_dim, self.dropout)

        if self.class_weight == "balanced":
            counts = np.bincount(y_map[tr_i], minlength=n_classes).astype(np.float32)
            counts = np.maximum(counts, 1.0)
            weights = counts.sum() / (n_classes * counts)
            crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        else:
            crit = nn.CrossEntropyLoss()

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        bs = min(max(self.batch_size, 256), max(32, len(tr_i)))
        n_tr = len(tr_i)

        best_loss = float("inf")
        best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
        wait = 0
        for _ in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n_tr)
            for start in range(0, n_tr, bs):
                idx_b = perm[start:start + bs]
                if len(idx_b) < 2:
                    continue
                opt.zero_grad()
                loss = crit(self.model_(X_tr[idx_b]), y_tr[idx_b])
                loss.backward()
                opt.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = float(crit(self.model_(X_va), y_va).item())
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        X_t = torch.tensor(np.asarray(X, dtype=np.float32))
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(X_t)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def binary_metrics_point(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def bootstrap_binary_ci(y_true, y_prob, n_boot: int = 1000, seed: int = 42, thresh: float = 0.5):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["auroc", "auprc", "f1", "bal_acc", "sensitivity", "specificity", "brier"]
    boots = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = binary_metrics_point(yt, y_prob[idx], thresh=thresh)
        for k in keys:
            boots[k].append(m[k])
    pt = binary_metrics_point(y_true, y_prob, thresh=thresh)
    out = {}
    for k in keys:
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out[k] = {"point": pt[k], "ci_lo": float(lo), "ci_hi": float(hi)}
    return out, boots


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]
