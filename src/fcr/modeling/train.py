"""
Model training, calibration, and evaluation per S9.

Protocol:
- Stratified 60/20/20 split (train/calibration/test).
- Preprocessing fit only on the training split.
- Base models: mini-batch Logistic Regression (SGD), Random Forest,
  Gradient Boosting, XGBoost, LightGBM.
- Iterative training inside the training split: mini-batches + epochs for
  logistic regression; sequential boosting rounds for tree boosters; full-batch
  ensembles (Random Forest) are not forced into epochs.
- Earlier stopping uses an internal validation slice carved from train only.
- Sigmoid and isotonic calibration are compared with K-fold cross-fitting on
  the calibration split, then the best method is refit on all calibration data.
- Model selection uses calibration Brier/log-loss (primary) and ROC-AUC/PR-AUC
  (secondary). The test split is evaluated exactly once for the selected model.
- Segment checks: employment type, income band, age band (metrics + calibration).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:  # pragma: no cover - depends on optional environment
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:  # pragma: no cover - depends on optional environment
    HAS_LGB = False


@dataclass(frozen=True)
class SplitConfig:
    """Data split configuration."""

    train_size: float = 0.6
    calib_size: float = 0.2
    test_size: float = 0.2
    random_state: int = 42
    stratify_col: str = "default_label"


@dataclass(frozen=True)
class ModelConfig:
    """Model hyperparameters and protocol settings in one place."""

    # Logistic Regression trained with mini-batches (SGD, log loss)
    lr_alpha: float = 1e-4
    lr_epochs: int = 30
    lr_batch_size: int = 512
    lr_learning_rate: str = "optimal"
    lr_early_stopping_epochs: int = 5

    # Random Forest
    rf_n_estimators: int = 500
    rf_max_depth: int | None = 15
    rf_min_samples_leaf: int = 10
    rf_n_jobs: int = -1

    # Gradient Boosting (sklearn)
    gb_n_estimators: int = 300
    gb_learning_rate: float = 0.05
    gb_max_depth: int = 5
    gb_subsample: float = 0.8
    gb_validation_fraction: float = 0.1
    gb_early_stopping_rounds: int = 30
    gb_tol: float = 1e-4

    # XGBoost
    xgb_n_estimators: int = 500
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 5
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_early_stopping_rounds: int = 30

    # LightGBM
    lgb_n_estimators: int = 500
    lgb_learning_rate: float = 0.05
    lgb_max_depth: int = 5
    lgb_subsample: float = 0.8
    lgb_subsample_freq: int = 1
    lgb_colsample_bytree: float = 0.8
    lgb_early_stopping_rounds: int = 30

    # Shared random state for model training / internal validation
    random_state: int = 42
    validation_fraction: float = 0.1

    # Calibration
    calibration_folds: int = 5
    calibration_methods: tuple[str, ...] = ("sigmoid", "isotonic")
    calibration_random_state: int = 2026

    # Segment checks
    income_quantiles: int = 5
    age_bins: tuple[int, ...] = (18, 30, 40, 50, 60, 76)
    age_labels: tuple[str, ...] = ("18-30", "30-40", "40-50", "50-60", "60-75")
    min_segment_size: int = 30
    curve_bins: int = 10


@dataclass
class SplitResult:
    """Result of stratified split."""

    X_train: pd.DataFrame
    X_calib: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_calib: pd.Series
    y_test: pd.Series


@dataclass
class ModelResult:
    """Result of one base model + selected calibration on the calibration split."""

    name: str
    model: "CalibratedCreditModel"
    selected_calibration: str
    p_calib_oof: np.ndarray
    metrics_calib: dict[str, float]
    curve_calib: dict[str, Any]
    calibration_comparison: dict[str, dict[str, Any]]
    segment_metrics_calib: dict[str, dict[str, Any]]
    training_info: dict[str, Any] = field(default_factory=dict)

    @property
    def brier_calib(self) -> float:
        return self.metrics_calib["brier"]

    @property
    def logloss_calib(self) -> float:
        return self.metrics_calib["logloss"]

    @property
    def roc_auc_calib(self) -> float:
        return self.metrics_calib["roc_auc"]

    @property
    def pr_auc_calib(self) -> float:
        return self.metrics_calib["pr_auc"]


@dataclass
class TrainingRun:
    """Complete T4 protocol result: comparison, selection, and one test pass."""

    split: SplitResult
    results: dict[str, ModelResult]
    selected_name: str
    selected_model: "CalibratedCreditModel"
    selected_calibration: str
    metrics_calib: dict[str, float]
    curve_calib: dict[str, Any]
    p_calib_oof: np.ndarray
    y_calib: np.ndarray
    p_test: np.ndarray
    y_test: np.ndarray
    test_metrics: dict[str, float]
    test_curve: dict[str, Any]
    test_segment_metrics: dict[str, dict[str, Any]]
    segment_bins: dict[str, Any]
    segment_metrics_calib: dict[str, dict[str, Any]]
    model_config: ModelConfig
    split_config: SplitConfig


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns."""
    exclude = {"default_label", "default_probability"}
    numeric: list[str] = []
    categorical: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build preprocessing pipeline: standardize numeric, one-hot encode categorical."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
        )
    return ColumnTransformer(transformers, remainder="drop")


def age_band_labels() -> list[str]:
    """Default age band labels used by EDA and segment checks."""
    return list(ModelConfig().age_labels)


def build_segment_bins(
    train_df: pd.DataFrame,
    n_quantiles: int = 5,
) -> tuple[np.ndarray, list[str]]:
    """Compute income band edges from train data only."""
    income = train_df["income"].astype(float).to_numpy()
    edges = np.unique(np.quantile(income, np.linspace(0.0, 1.0, n_quantiles + 1)))
    if len(edges) < 2:
        raise ValueError("Income has no variation; cannot build income bands")
    labels = [f"Q{i + 1}" for i in range(len(edges) - 1)]
    return edges, labels


def assign_segments(
    df: pd.DataFrame,
    income_edges: np.ndarray,
    income_labels: list[str],
    age_bins: tuple[int, ...] | None = None,
    age_labels: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Assign employment, income band, and age band segments."""
    config = ModelConfig()
    age_bins = config.age_bins if age_bins is None else age_bins
    age_labels = config.age_labels if age_labels is None else age_labels
    out = pd.DataFrame(index=df.index)
    if "employment_type" in df.columns:
        out["employment_type"] = df["employment_type"].astype(str)
    income = df["income"].astype(float).clip(
        lower=float(income_edges[0]), upper=float(income_edges[-1])
    )
    out["income_band"] = pd.cut(
        income,
        bins=income_edges,
        include_lowest=True,
        labels=income_labels,
    )
    age = df["age"].astype(float).clip(
        lower=float(age_bins[0]), upper=float(age_bins[-1])
    )
    out["age_band"] = pd.cut(
        age,
        bins=list(age_bins),
        include_lowest=True,
        labels=list(age_labels),
    )
    return out


def stratified_split(df: pd.DataFrame, config: SplitConfig | None = None) -> SplitResult:
    """Stratified 60/20/20 split on default_label."""
    if config is None:
        config = SplitConfig()
    if abs(config.train_size + config.calib_size + config.test_size - 1.0) > 1e-9:
        raise ValueError("Split sizes must add up to 1.0")

    X = df.drop(columns=[config.stratify_col, "default_probability"], errors="ignore")
    y = df[config.stratify_col]

    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=config.calib_size + config.test_size,
        random_state=config.random_state,
    )
    train_idx, temp_idx = next(sss1.split(X, y))
    X_train, X_temp = X.iloc[train_idx], X.iloc[temp_idx]
    y_train, y_temp = y.iloc[train_idx], y.iloc[temp_idx]

    calib_frac = config.calib_size / (config.calib_size + config.test_size)
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=1.0 - calib_frac,
        random_state=config.random_state + 1,
    )
    calib_idx, test_idx = next(sss2.split(X_temp, y_temp))
    X_calib, X_test = X_temp.iloc[calib_idx], X_temp.iloc[test_idx]
    y_calib, y_test = y_temp.iloc[calib_idx], y_temp.iloc[test_idx]

    return SplitResult(X_train, X_calib, X_test, y_train, y_calib, y_test)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute Brier, log-loss, ROC-AUC, and PR-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def _safe_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    out: dict[str, float | None] = {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute reliability curve data and expected calibration error."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    bin_true = np.zeros(n_bins)
    bin_pred = np.zeros(n_bins)
    bin_count = np.zeros(n_bins)
    for i in range(n_bins):
        mask = bin_ids == i
        if mask.sum() > 0:
            bin_true[i] = y_true[mask].mean()
            bin_pred[i] = y_prob[mask].mean()
            bin_count[i] = int(mask.sum())

    total = max(len(y_true), 1)
    ece = float(np.sum(bin_count / total * np.abs(bin_true - bin_pred)))
    return {
        "bin_true": bin_true.tolist(),
        "bin_pred": bin_pred.tolist(),
        "bin_count": bin_count.astype(int).tolist(),
        "bin_edges": bins.tolist(),
        "ece": ece,
    }


def _calibration_summary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int) -> dict[str, float]:
    curve = calibration_curve_data(y_true, y_prob, n_bins=n_bins)
    mean_pred = float(np.mean(y_prob))
    observed = float(np.mean(y_true))
    return {
        "mean_pred": mean_pred,
        "observed_rate": observed,
        "calibration_gap": float(abs(mean_pred - observed)),
        "ece": curve["ece"],
    }


def segment_metrics(
    segment_frame: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    segment_cols: list[str],
    min_size: int = 30,
    n_bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Compute metrics and calibration checks per segment."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    results: dict[str, dict[str, Any]] = {}
    for col in segment_cols:
        if col not in segment_frame.columns:
            continue
        seg_results: dict[str, Any] = {}
        for val, idx in segment_frame.groupby(col, observed=True).indices.items():
            idx = np.asarray(idx)
            if len(idx) < min_size:
                continue
            entry: dict[str, Any] = {"count": int(len(idx))}
            entry.update(_safe_metrics(y_true[idx], y_prob[idx]))
            entry.update(_calibration_summary(y_true[idx], y_prob[idx], n_bins=n_bins))
            seg_results[str(val)] = entry
        results[col] = seg_results
    return results


def _logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class ProbabilityCalibrator:
    """Sigmoid (Platt-like on log-odds) or isotonic probability calibrator."""

    def __init__(self, method: Literal["sigmoid", "isotonic"] = "sigmoid"):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(f"Unknown calibration method: {method}")
        self.method = method
        self.model_: Any = None

    def fit(self, prob: np.ndarray, y: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y, dtype=int)
        if self.method == "sigmoid":
            z = _logit(p).reshape(-1, 1)
            self.model_ = LogisticRegression(
                alpha=1e-6,
                max_iter=1000,
                solver="auto",
            ).fit(z, y)
        else:
            self.model_ = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, prob: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "sigmoid":
            z = _logit(p).reshape(-1, 1)
            out = self.model_.predict_proba(z)[:, 1]
        else:
            out = self.model_.predict(p)
        return np.clip(out, 0.0, 1.0)


class CalibratedCreditModel:
    """Fitted base pipeline + fitted probability calibrator."""

    def __init__(
        self,
        base_model: Pipeline,
        calibrator: ProbabilityCalibrator,
        method: str,
    ):
        self.base_model = base_model
        self.calibrator = calibrator
        self.method = method

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        return self.calibrator.predict(raw)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_pd(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_pd(X) >= threshold).astype(int)


def get_base_models(config: ModelConfig) -> dict[str, Any]:
    """Get base model instances (unfitted) for the five models in the brief."""
    models: dict[str, Any] = {
        "LogisticRegression": SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=config.lr_alpha,
            learning_rate=config.lr_learning_rate,
            random_state=config.random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            n_jobs=config.rf_n_jobs,
            random_state=config.random_state,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=config.gb_n_estimators,
            learning_rate=config.gb_learning_rate,
            max_depth=config.gb_max_depth,
            subsample=config.gb_subsample,
            validation_fraction=config.gb_validation_fraction,
            n_iter_no_change=config.gb_early_stopping_rounds,
            tol=config.gb_tol,
            random_state=config.random_state,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            random_state=config.random_state,
            eval_metric="logloss",
            n_jobs=-1,
            early_stopping_rounds=config.xgb_early_stopping_rounds,
        )
    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=config.lgb_n_estimators,
            learning_rate=config.lgb_learning_rate,
            max_depth=config.lgb_max_depth,
            subsample=config.lgb_subsample,
            subsample_freq=config.lgb_subsample_freq,
            colsample_bytree=config.lgb_colsample_bytree,
            random_state=config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
    return models


def _internal_validation_indices(
    y: np.ndarray,
    validation_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split train into fit/validation for early stopping (never touches calib/test)."""
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state,
    )
    fit_idx, val_idx = next(sss.split(np.zeros(len(y)), y))
    return fit_idx, val_idx


def _mini_batch_epochs(
    model: SGDClassifier,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    classes: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Run partial_fit over shuffled mini-batches for a number of epochs."""
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            model.partial_fit(X[batch], y[batch], classes=classes)


def fit_minibatch_logistic(
    X: np.ndarray,
    y: np.ndarray,
    config: ModelConfig,
) -> tuple[SGDClassifier, dict[str, Any]]:
    """Train logistic regression with mini-batches and epochs, early-stopped on internal validation."""
    y = np.asarray(y, dtype=int)
    classes = np.unique(y)
    fit_idx, val_idx = _internal_validation_indices(
        y, config.validation_fraction, config.random_state
    )
    X_fit, y_fit = X[fit_idx], y[fit_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    rng = np.random.default_rng(config.random_state)

    probe = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=config.lr_alpha,
        learning_rate=config.lr_learning_rate,
        random_state=config.random_state,
    )
    best_loss = float("inf")
    best_epoch = 1
    bad_epochs = 0
    for epoch in range(1, config.lr_epochs + 1):
        _mini_batch_epochs(
            probe,
            X_fit,
            y_fit,
            epochs=1,
            batch_size=config.lr_batch_size,
            classes=classes,
            rng=rng,
        )
        val_prob = probe.predict_proba(X_val)[:, 1]
        val_loss = float(log_loss(y_val, np.clip(val_prob, 0.0, 1.0), labels=[0, 1]))
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.lr_early_stopping_epochs:
                break

    # Refit on the full training split using the selected epoch count.
    final = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=config.lr_alpha,
        learning_rate=config.lr_learning_rate,
        random_state=config.random_state,
    )
    _mini_batch_epochs(
        final,
        X,
        y,
        epochs=best_epoch,
        batch_size=config.lr_batch_size,
        classes=classes,
        rng=np.random.default_rng(config.random_state + 1),
    )
    return final, {
        "training": "mini_batch_sgd",
        "epochs_run": best_epoch,
        "batch_size": config.lr_batch_size,
        "internal_val_logloss": best_loss,
    }


def _fit_base_model(
    name: str,
    X_train_trans: np.ndarray,
    y_train: np.ndarray,
    config: ModelConfig,
) -> tuple[Any, dict[str, Any]]:
    """Fit one base model inside the training split only."""
    y_train = np.asarray(y_train, dtype=int)
    if name == "LogisticRegression":
        return fit_minibatch_logistic(X_train_trans, y_train, config)

    if name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            n_jobs=config.rf_n_jobs,
            random_state=config.random_state,
        )
        model.fit(X_train_trans, y_train)
        return model, {
            "training": "full_batch",
            "n_estimators": config.rf_n_estimators,
        }

    if name == "GradientBoosting":
        model = GradientBoostingClassifier(
            n_estimators=config.gb_n_estimators,
            learning_rate=config.gb_learning_rate,
            max_depth=config.gb_max_depth,
            subsample=config.gb_subsample,
            validation_fraction=config.gb_validation_fraction,
            n_iter_no_change=config.gb_early_stopping_rounds,
            tol=config.gb_tol,
            random_state=config.random_state,
        )
        model.fit(X_train_trans, y_train)
        return model, {
            "training": "sequential_rounds",
            "n_estimators_run": int(getattr(model, "n_estimators_", config.gb_n_estimators)),
        }

    fit_idx, val_idx = _internal_validation_indices(
        y_train, config.validation_fraction, config.random_state
    )
    X_fit, y_fit = X_train_trans[fit_idx], y_train[fit_idx]
    X_val, y_val = X_train_trans[val_idx], y_train[val_idx]

    if name == "XGBoost":
        probe = xgb.XGBClassifier(
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            random_state=config.random_state,
            eval_metric="logloss",
            n_jobs=-1,
            early_stopping_rounds=config.xgb_early_stopping_rounds,
        )
        probe.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        best_rounds = int(getattr(probe, "best_iteration", config.xgb_n_estimators - 1)) + 1
        final = xgb.XGBClassifier(
            n_estimators=best_rounds,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            random_state=config.random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )
        final.fit(X_train_trans, y_train, verbose=False)
        return final, {
            "training": "sequential_rounds",
            "rounds_run": best_rounds,
        }

    if name == "LightGBM":
        probe = lgb.LGBMClassifier(
            n_estimators=config.lgb_n_estimators,
            learning_rate=config.lgb_learning_rate,
            max_depth=config.lgb_max_depth,
            subsample=config.lgb_subsample,
            subsample_freq=config.lgb_subsample_freq,
            colsample_bytree=config.lgb_colsample_bytree,
            random_state=config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        probe.fit(
            X_fit,
            y_fit,
            eval_X=(X_val,),
            eval_y=(y_val,),
            callbacks=[lgb.early_stopping(config.lgb_early_stopping_rounds, verbose=False)],
        )
        best_rounds = int(getattr(probe, "best_iteration_", 0) or config.lgb_n_estimators)
        best_rounds = max(1, min(best_rounds, config.lgb_n_estimators))
        final = lgb.LGBMClassifier(
            n_estimators=best_rounds,
            learning_rate=config.lgb_learning_rate,
            max_depth=config.lgb_max_depth,
            subsample=config.lgb_subsample,
            subsample_freq=config.lgb_subsample_freq,
            colsample_bytree=config.lgb_colsample_bytree,
            random_state=config.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        final.fit(X_train_trans, y_train)
        return final, {
            "training": "sequential_rounds",
            "rounds_run": best_rounds,
        }

    raise ValueError(f"Unknown model: {name}")


def calibrate_and_select(
    base_pipeline: Pipeline,
    X_calib: pd.DataFrame,
    y_calib: np.ndarray,
    config: ModelConfig,
) -> tuple[
    CalibratedCreditModel,
    str,
    np.ndarray,
    dict[str, dict[str, Any]],
]:
    """
    Compare calibration methods with K-fold cross-fitting on the calibration split.

    Cross-fitting gives out-of-fold calibrated probabilities for honest method
    selection and model comparison. The selected calibrator is then refit on all
    calibration predictions.
    """
    y_calib = np.asarray(y_calib, dtype=int)
    raw_calib = np.clip(base_pipeline.predict_proba(X_calib)[:, 1], 1e-6, 1.0 - 1e-6)
    skf = StratifiedKFold(
        n_splits=config.calibration_folds,
        shuffle=True,
        random_state=config.calibration_random_state,
    )
    fold_splits = list(skf.split(raw_calib.reshape(-1, 1), y_calib))

    comparison: dict[str, dict[str, Any]] = {}
    oof_by_method: dict[str, np.ndarray] = {}
    for method in config.calibration_methods:
        oof = np.empty(len(y_calib), dtype=float)
        for fit_idx, val_idx in fold_splits:
            calibrator = ProbabilityCalibrator(method).fit(raw_calib[fit_idx], y_calib[fit_idx])
            oof[val_idx] = calibrator.predict(raw_calib[val_idx])
        oof = np.clip(oof, 0.0, 1.0)
        oof_by_method[method] = oof
        comparison[method] = {
            "metrics": compute_metrics(y_calib, oof),
            "curve": calibration_curve_data(y_calib, oof, n_bins=config.curve_bins),
        }

    def _key(method: str) -> tuple[float, float, float, float]:
        m = comparison[method]["metrics"]
        return (m["brier"], m["logloss"], -m["roc_auc"], -m["pr_auc"])

    best_method = min(comparison.keys(), key=_key)
    final_calibrator = ProbabilityCalibrator(best_method).fit(raw_calib, y_calib)
    calibrated = CalibratedCreditModel(base_pipeline, final_calibrator, best_method)
    return calibrated, best_method, oof_by_method[best_method], comparison


def select_best_model(
    results: dict[str, ModelResult],
    primary: str = "brier",
) -> tuple[str, ModelResult]:
    """Select best model by primary metric on calibration (secondary tie-breakers)."""
    if not results:
        raise ValueError("No model results to select from")

    if primary == "brier":
        best_name = min(
            results,
            key=lambda k: (
                results[k].metrics_calib["brier"],
                results[k].metrics_calib["logloss"],
                -results[k].metrics_calib["roc_auc"],
                -results[k].metrics_calib["pr_auc"],
            ),
        )
    elif primary == "logloss":
        best_name = min(
            results,
            key=lambda k: (
                results[k].metrics_calib["logloss"],
                results[k].metrics_calib["brier"],
                -results[k].metrics_calib["roc_auc"],
                -results[k].metrics_calib["pr_auc"],
            ),
        )
    elif primary == "roc_auc":
        best_name = max(results, key=lambda k: results[k].metrics_calib["roc_auc"])
    elif primary == "pr_auc":
        best_name = max(results, key=lambda k: results[k].metrics_calib["pr_auc"])
    else:
        raise ValueError(f"Unknown primary metric: {primary}")

    return best_name, results[best_name]


def run_training_protocol(
    df: pd.DataFrame,
    split_config: SplitConfig | None = None,
    model_config: ModelConfig | None = None,
) -> TrainingRun:
    """Run the full S9 protocol and evaluate test exactly once for the winner."""
    if split_config is None:
        split_config = SplitConfig()
    if model_config is None:
        model_config = ModelConfig()

    # 1. Split (test is held out until the final evaluation).
    split = stratified_split(df, split_config)
    y_train = split.y_train.to_numpy(dtype=int)
    y_calib = split.y_calib.to_numpy(dtype=int)
    y_test = split.y_test.to_numpy(dtype=int)

    # 2. Preprocessing fit on train only.
    numeric_cols, categorical_cols = get_feature_columns(split.X_train)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_train_trans = np.asarray(preprocessor.fit_transform(split.X_train))

    # Segment bins from train only.
    income_edges, income_labels = build_segment_bins(
        split.X_train, model_config.income_quantiles
    )
    segment_bins = {
        "income_edges": [float(x) for x in income_edges],
        "income_labels": income_labels,
        "age_bins": list(model_config.age_bins),
        "age_labels": list(model_config.age_labels),
    }
    segment_cols = ["employment_type", "income_band", "age_band"]
    calib_segments = assign_segments(
        split.X_calib,
        income_edges,
        income_labels,
        model_config.age_bins,
        model_config.age_labels,
    )
    test_segments = assign_segments(
        split.X_test,
        income_edges,
        income_labels,
        model_config.age_bins,
        model_config.age_labels,
    )

    # 3. Train each base model inside train and calibrate on calib.
    base_models = get_base_models(model_config)
    results: dict[str, ModelResult] = {}
    for name in base_models:
        print(f"[T4] Training {name}...")
        fitted_model, training_info = _fit_base_model(
            name, X_train_trans, y_train, model_config
        )
        base_pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", fitted_model),
            ]
        )
        calibrated, best_method, p_calib_oof, comparison = calibrate_and_select(
            base_pipeline, split.X_calib, y_calib, model_config
        )
        metrics_calib = comparison[best_method]["metrics"]
        curve_calib = comparison[best_method]["curve"]
        seg_calib = segment_metrics(
            calib_segments,
            y_calib,
            p_calib_oof,
            segment_cols,
            min_size=model_config.min_segment_size,
            n_bins=model_config.curve_bins,
        )
        print(
            f"[T4] {name}: method={best_method} "
            f"Brier={metrics_calib['brier']:.5f} "
            f"LogLoss={metrics_calib['logloss']:.5f} "
            f"ROC-AUC={metrics_calib['roc_auc']:.5f} "
            f"PR-AUC={metrics_calib['pr_auc']:.5f}"
        )
        results[name] = ModelResult(
            name=name,
            model=calibrated,
            selected_calibration=best_method,
            p_calib_oof=p_calib_oof,
            metrics_calib=metrics_calib,
            curve_calib=curve_calib,
            calibration_comparison=comparison,
            segment_metrics_calib=seg_calib,
            training_info=training_info,
        )

    # 4. Select on calibration only.
    selected_name, selected = select_best_model(results, primary="brier")
    print(f"[T4] Selected model: {selected_name} ({selected.selected_calibration})")

    # 5. Single test evaluation of the selected model.
    p_test = selected.model.predict_pd(split.X_test)
    test_metrics = compute_metrics(y_test, p_test)
    test_curve = calibration_curve_data(y_test, p_test, n_bins=model_config.curve_bins)
    test_segments_metrics = segment_metrics(
        test_segments,
        y_test,
        p_test,
        segment_cols,
        min_size=model_config.min_segment_size,
        n_bins=model_config.curve_bins,
    )
    print(
        f"[T4] Test (selected only): Brier={test_metrics['brier']:.5f} "
        f"LogLoss={test_metrics['logloss']:.5f} "
        f"ROC-AUC={test_metrics['roc_auc']:.5f} "
        f"PR-AUC={test_metrics['pr_auc']:.5f}"
    )

    return TrainingRun(
        split=split,
        results=results,
        selected_name=selected_name,
        selected_model=selected.model,
        selected_calibration=selected.selected_calibration,
        metrics_calib=selected.metrics_calib,
        curve_calib=selected.curve_calib,
        p_calib_oof=selected.p_calib_oof,
        y_calib=y_calib,
        p_test=p_test,
        y_test=y_test,
        test_metrics=test_metrics,
        test_curve=test_curve,
        test_segment_metrics=test_segments_metrics,
        segment_bins=segment_bins,
        segment_metrics_calib=selected.segment_metrics_calib,
        model_config=model_config,
        split_config=split_config,
    )


def print_summary_table(results: dict[str, ModelResult]) -> None:
    """Print calibration-set comparison table."""
    print("\n" + "=" * 105)
    print("MODEL COMPARISON (Calibration Set - selection)")
    print("=" * 105)
    print(
        f"{'Model':<22} {'Calib':<10} {'Brier':>10} {'LogLoss':>10} "
        f"{'ROC-AUC':>10} {'PR-AUC':>10}"
    )
    print("-" * 105)
    for name, r in sorted(results.items(), key=lambda x: x[1].brier_calib):
        print(
            f"{name:<22} {r.selected_calibration:<10} "
            f"{r.brier_calib:>10.5f} {r.logloss_calib:>10.5f} "
            f"{r.roc_auc_calib:>10.5f} {r.pr_auc_calib:>10.5f}"
        )


def training_run_to_report(run: TrainingRun) -> dict[str, Any]:
    """Convert the training run to a JSON-serialisable report."""
    return {
        "split_config": asdict(run.split_config),
        "model_config": asdict(run.model_config),
        "split_sizes": {
            "train": int(len(run.split.X_train)),
            "calib": int(len(run.split.X_calib)),
            "test": int(len(run.split.X_test)),
        },
        "split_default_rates": {
            "train": float(run.split.y_train.mean()),
            "calib": float(run.split.y_calib.mean()),
            "test": float(run.split.y_test.mean()),
        },
        "segment_bins": run.segment_bins,
        "models": {
            name: {
                "selected_calibration": r.selected_calibration,
                "training_info": r.training_info,
                "metrics_calib": r.metrics_calib,
                "curve_calib": r.curve_calib,
                "calibration_comparison": r.calibration_comparison,
                "segment_metrics_calib": r.segment_metrics_calib,
            }
            for name, r in run.results.items()
        },
        "selected_model": run.selected_name,
        "selected_calibration": run.selected_calibration,
        "metrics_calib_selected": run.metrics_calib,
        "curve_calib_selected": run.curve_calib,
        "test_metrics": run.test_metrics,
        "test_curve": run.test_curve,
        "test_segment_metrics": run.test_segment_metrics,
        "calib_segment_metrics": run.segment_metrics_calib,
    }


# Backwards-compatible name used by older scripts/tests.
train_and_evaluate = run_training_protocol
