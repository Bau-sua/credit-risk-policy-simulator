"""
Model training, calibration, and evaluation per S9.

- Stratified 60/20/20 split (train/calibration/test)
- Preprocessing fit only on train
- Models: LogisticRegression, RandomForest, GradientBoosting, XGBoost, LightGBM
- Calibration: sigmoid (Platt) and isotonic on calibration set
- Selection: primary Brier/log-loss, secondary ROC-AUC/PR-AUC
- Segment checks: employment, income band, age band
- Iterative training with early stopping on calibration loss where applicable
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


class CalibratedModel(BaseEstimator, ClassifierMixin):
    """Wrapper that applies Platt (sigmoid) or isotonic calibration to a fitted model."""

    def __init__(self, base_model, method: str = "sigmoid"):
        self.base_model = base_model
        self.method = method
        self.calibrator_ = None

    def fit(self, X, y):
        # Get uncalibrated probabilities
        p = self.base_model.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            self.calibrator_ = LogisticRegression().fit(p.reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        return self

    def predict_proba(self, X):
        p = self.base_model.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            p_cal = self.calibrator_.predict_proba(p.reshape(-1, 1))[:, 1]
        else:
            p_cal = self.calibrator_.predict(p)
        return np.vstack([1 - p_cal, p_cal]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {"base_model": self.base_model, "method": self.method}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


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
    """Model hyperparameters - all in one place, no magic numbers."""
    # Logistic Regression
    lr_C: float = 1.0
    lr_max_iter: int = 1000
    lr_solver: str = "lbfgs"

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
    gb_random_state: int = 42

    # XGBoost
    xgb_n_estimators: int = 500
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 5
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_random_state: int = 42
    xgb_early_stopping_rounds: int = 30

    # LightGBM
    lgb_n_estimators: int = 500
    lgb_learning_rate: float = 0.05
    lgb_max_depth: int = 5
    lgb_subsample: float = 0.8
    lgb_colsample_bytree: float = 0.8
    lgb_random_state: int = 42
    lgb_early_stopping_rounds: int = 30

    # Calibration
    calib_method: Literal["sigmoid", "isotonic"] = "sigmoid"
    calib_cv: int = 5  # for CalibratedClassifierCV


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
    """Result of model training and evaluation."""
    name: str
    model: Pipeline
    # Probabilities on each split
    p_train: np.ndarray
    p_calib: np.ndarray
    p_test: np.ndarray
    # Metrics on calibration set (for selection)
    brier_calib: float
    logloss_calib: float
    roc_auc_calib: float
    pr_auc_calib: float
    # Metrics on test set (final report)
    brier_test: float
    logloss_test: float
    roc_auc_test: float
    pr_auc_test: float
    # Calibration curve data
    calib_curve: dict = field(default_factory=dict)
    # Segment metrics
    segment_metrics: dict = field(default_factory=dict)


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns."""
    exclude = {"default_label", "default_probability"}
    numeric = []
    categorical = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build preprocessing pipeline: standardize numeric, one-hot encode categorical."""
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
    return ColumnTransformer(transformers, remainder="drop")


def get_base_models(config: ModelConfig) -> dict[str, Pipeline]:
    """Get base model pipelines (unfitted)."""
    models = {}

    # Logistic Regression (lbfgs doesn't support n_jobs)
    models["LogisticRegression"] = LogisticRegression(
        C=config.lr_C,
        max_iter=config.lr_max_iter,
        solver=config.lr_solver,
        random_state=config.gb_random_state,
    )

    # Random Forest
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=config.rf_n_estimators,
        max_depth=config.rf_max_depth,
        min_samples_leaf=config.rf_min_samples_leaf,
        n_jobs=config.rf_n_jobs,
        random_state=config.gb_random_state,
    )

    # Gradient Boosting (sklearn)
    models["GradientBoosting"] = GradientBoostingClassifier(
        n_estimators=config.gb_n_estimators,
        learning_rate=config.gb_learning_rate,
        max_depth=config.gb_max_depth,
        subsample=config.gb_subsample,
        random_state=config.gb_random_state,
    )

    # XGBoost
    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            random_state=config.xgb_random_state,
            eval_metric="logloss",
            n_jobs=-1,
            early_stopping_rounds=config.xgb_early_stopping_rounds,
        )

    # LightGBM
    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=config.lgb_n_estimators,
            learning_rate=config.lgb_learning_rate,
            max_depth=config.lgb_max_depth,
            subsample=config.lgb_subsample,
            colsample_bytree=config.lgb_colsample_bytree,
            random_state=config.lgb_random_state,
            n_jobs=-1,
            verbose=-1,
        )

    return models


def stratified_split(
    df: pd.DataFrame,
    config: SplitConfig,
) -> SplitResult:
    """Stratified 60/20/20 split on default_label."""
    assert abs(config.train_size + config.calib_size + config.test_size - 1.0) < 1e-9

    X = df.drop(columns=[config.stratify_col, "default_probability"], errors="ignore")
    y = df[config.stratify_col]

    # First split: train vs (calib + test)
    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=config.calib_size + config.test_size,
        random_state=config.random_state,
    )
    train_idx, temp_idx = next(sss1.split(X, y))

    X_train, X_temp = X.iloc[train_idx], X.iloc[temp_idx]
    y_train, y_temp = y.iloc[train_idx], y.iloc[temp_idx]

    # Second split: calib vs test from temp
    calib_frac = config.calib_size / (config.calib_size + config.test_size)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1 - calib_frac, random_state=config.random_state + 1)
    calib_idx, test_idx = next(sss2.split(X_temp, y_temp))

    X_calib, X_test = X_temp.iloc[calib_idx], X_temp.iloc[test_idx]
    y_calib, y_test = y_temp.iloc[calib_idx], y_temp.iloc[test_idx]

    return SplitResult(X_train, X_calib, X_test, y_train, y_calib, y_test)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute all evaluation metrics."""
    return {
        "brier": brier_score_loss(y_true, y_prob),
        "logloss": log_loss(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def calibration_curve_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Compute calibration curve (reliability diagram) data."""
    bins = np.linspace(0, 1, n_bins + 1)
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
            bin_count[i] = mask.sum()

    return {
        "bin_true": bin_true,
        "bin_pred": bin_pred,
        "bin_count": bin_count,
        "bin_edges": bins,
    }


def segment_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    segment_cols: list[str],
) -> dict:
    """Compute metrics per segment."""
    results = {}
    for col in segment_cols:
        if col not in df.columns:
            continue
        seg_results = {}
        for val, idx in df.groupby(col).indices.items():
            if len(idx) < 30:  # skip tiny segments
                continue
            seg_results[str(val)] = compute_metrics(y_true[idx], y_prob[idx])
        results[col] = seg_results
    return results


def train_and_evaluate(
    df: pd.DataFrame,
    split_config: SplitConfig | None = None,
    model_config: ModelConfig | None = None,
    calibrate: bool = True,
) -> dict[str, ModelResult]:
    """
    Full training pipeline per S9:
    1. Stratified 60/20/20 split
    2. Preprocessing fit on train only
    3. Train base models on train
    4. Calibrate on calibration set (sigmoid & isotonic)
    5. Evaluate on calibration (selection) and test (final report)
    6. Segment checks
    """
    if split_config is None:
        split_config = SplitConfig()
    if model_config is None:
        model_config = ModelConfig()

    # 1. Split
    split = stratified_split(df, split_config)

    # 2. Preprocessing
    numeric_cols, categorical_cols = get_feature_columns(split.X_train)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # 3. Base models
    base_models = get_base_models(model_config)

    results = {}

    for name, base_model in base_models.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        print(f"{'='*60}")

        # Build pipeline
        pipe = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(base_model)),
        ])

        # Fit on train
        if name in ("XGBoost", "LightGBM") and HAS_XGB:
            # These support early stopping with eval_set
            X_train_trans = preprocessor.fit_transform(split.X_train)
            X_calib_trans = preprocessor.transform(split.X_calib)

            if name == "XGBoost":
                base_model.fit(
                    X_train_trans, split.y_train,
                    eval_set=[(X_calib_trans, split.y_calib)],
                    verbose=False,
                )
            else:  # LightGBM
                base_model.fit(
                    X_train_trans, split.y_train,
                    eval_set=[(X_calib_trans, split.y_calib)],
                    callbacks=[lgb.early_stopping(model_config.lgb_early_stopping_rounds, verbose=False)],
                )
            # Rebuild pipeline with fitted preprocessor + fitted model
            pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("model", base_model),
            ])
        else:
            pipe.fit(split.X_train, split.y_train)

        # 4. Calibration on calibration set
        if calibrate:
            # Try both sigmoid and isotonic, pick better on calibration
            best_calib = None
            best_brier = float("inf")
            best_method = None

            # Transform calibration data through preprocessor
            X_calib_trans = pipe.named_steps["preprocessor"].transform(split.X_calib)
            fitted_model = pipe.named_steps["model"]

            for method in ("sigmoid", "isotonic"):
                try:
                    calibrated = CalibratedModel(fitted_model, method=method)
                    calibrated.fit(X_calib_trans, split.y_calib)
                    p_calib = calibrated.predict_proba(X_calib_trans)[:, 1]
                    brier = brier_score_loss(split.y_calib, p_calib)
                    if brier < best_brier:
                        best_brier = brier
                        best_calib = calibrated
                        best_method = method
                except Exception as e:
                    print(f"  Calibration {method} failed: {e}")

            if best_calib is not None:
                # Rebuild pipeline with calibrated model
                pipe = Pipeline([
                    ("preprocessor", pipe.named_steps["preprocessor"]),
                    ("model", best_calib),
                ])
                print(f"  Selected calibration: {best_method}")

        # 5. Predict on all splits
        p_train = pipe.predict_proba(split.X_train)[:, 1]
        p_calib = pipe.predict_proba(split.X_calib)[:, 1]
        p_test = pipe.predict_proba(split.X_test)[:, 1]

        # Metrics on calibration (for selection)
        calib_metrics = compute_metrics(split.y_calib.values, p_calib)
        test_metrics = compute_metrics(split.y_test.values, p_test)

        # Calibration curves
        calib_curve = calibration_curve_data(split.y_calib.values, p_calib)
        test_curve = calibration_curve_data(split.y_test.values, p_test)

        # 6. Segment metrics on calibration set
        segment_cols = ["employment_type", "age"]
        # Add income bands
        split.X_calib = split.X_calib.copy()
        split.X_calib["income_band"] = pd.qcut(split.X_calib["income"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
        segment_cols.append("income_band")

        seg_metrics = segment_metrics(split.X_calib, split.y_calib.values, p_calib, segment_cols)

        # Age bands for segment metrics
        split.X_calib["age_band"] = pd.cut(
            split.X_calib["age"],
            bins=[18, 30, 40, 50, 60, 75],
            labels=["18-30", "30-40", "40-50", "50-60", "60-75"]
        )
        segment_cols.append("age_band")

        results[name] = ModelResult(
            name=name,
            model=pipe,
            p_train=p_train,
            p_calib=p_calib,
            p_test=p_test,
            brier_calib=calib_metrics["brier"],
            logloss_calib=calib_metrics["logloss"],
            roc_auc_calib=calib_metrics["roc_auc"],
            pr_auc_calib=calib_metrics["pr_auc"],
            brier_test=test_metrics["brier"],
            logloss_test=test_metrics["logloss"],
            roc_auc_test=test_metrics["roc_auc"],
            pr_auc_test=test_metrics["pr_auc"],
            calib_curve={"calib": calib_curve, "test": test_curve},
            segment_metrics=seg_metrics,
        )

        print(f"  Calib: Brier={calib_metrics['brier']:.5f}, LogLoss={calib_metrics['logloss']:.5f}, "
              f"ROC-AUC={calib_metrics['roc_auc']:.5f}, PR-AUC={calib_metrics['pr_auc']:.5f}")
        print(f"  Test:  Brier={test_metrics['brier']:.5f}, LogLoss={test_metrics['logloss']:.5f}, "
              f"ROC-AUC={test_metrics['roc_auc']:.5f}, PR-AUC={test_metrics['pr_auc']:.5f}")

    return results


def select_best_model(results: dict[str, ModelResult], primary: str = "brier") -> tuple[str, ModelResult]:
    """Select best model by primary metric on calibration set."""
    if primary == "brier":
        best_name = min(results.keys(), key=lambda k: results[k].brier_calib)
    elif primary == "logloss":
        best_name = min(results.keys(), key=lambda k: results[k].logloss_calib)
    elif primary == "roc_auc":
        best_name = max(results.keys(), key=lambda k: results[k].roc_auc_calib)
    elif primary == "pr_auc":
        best_name = max(results.keys(), key=lambda k: results[k].pr_auc_calib)
    else:
        raise ValueError(f"Unknown primary metric: {primary}")

    return best_name, results[best_name]


def print_summary_table(results: dict[str, ModelResult]) -> None:
    """Print comparison table."""
    print(f"\n{'='*100}")
    print("MODEL COMPARISON (Calibration Set - Selection)")
    print(f"{'='*100}")
    print(f"{'Model':<25} {'Brier':>10} {'LogLoss':>10} {'ROC-AUC':>10} {'PR-AUC':>10}")
    print("-" * 100)
    for name, r in sorted(results.items(), key=lambda x: x[1].brier_calib):
        print(f"{name:<25} {r.brier_calib:>10.5f} {r.logloss_calib:>10.5f} {r.roc_auc_calib:>10.5f} {r.pr_auc_calib:>10.5f}")

    print(f"\n{'='*100}")
    print("MODEL COMPARISON (Test Set - Final Report)")
    print(f"{'='*100}")
    print(f"{'Model':<25} {'Brier':>10} {'LogLoss':>10} {'ROC-AUC':>10} {'PR-AUC':>10}")
    print("-" * 100)
    for name, r in sorted(results.items(), key=lambda x: x[1].brier_test):
        print(f"{name:<25} {r.brier_test:>10.5f} {r.logloss_test:>10.5f} {r.roc_auc_test:>10.5f} {r.pr_auc_test:>10.5f}")


if __name__ == "__main__":
    from src.fcr.data.generator import load_dataset

    df = load_dataset("data/synthetic_credit_risk.parquet")
    results = train_and_evaluate(df)
    print_summary_table(results)

    best_name, best = select_best_model(results, primary="brier")
    print(f"\n>>> Best model (by Brier on calibration): {best_name}")
    print(f"    Test Brier: {best.brier_test:.5f}, ROC-AUC: {best.roc_auc_test:.5f}")