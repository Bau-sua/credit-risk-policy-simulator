"""
Tests for modeling module per S9.
"""

import numpy as np
import pandas as pd
import pytest

from src.fcr.modeling.train import (
    ModelConfig,
    SplitConfig,
    stratified_split,
    get_feature_columns,
    build_preprocessor,
    get_base_models,
    compute_metrics,
    calibration_curve_data,
    segment_metrics,
    train_and_evaluate,
    select_best_model,
)


@pytest.fixture(scope="session")
def sample_data() -> pd.DataFrame:
    """Small dataset for testing."""
    from src.fcr.data.generator import GeneratorConfig, generate_synthetic_data
    config = GeneratorConfig(n_samples=5000, random_seed=999)
    return generate_synthetic_data(config)


class TestSplit:
    """Tests for stratified splitting."""

    def test_split_sizes(self, sample_data: pd.DataFrame):
        config = SplitConfig(train_size=0.6, calib_size=0.2, test_size=0.2, random_state=42)
        split = stratified_split(sample_data, config)
        n = len(sample_data)
        assert len(split.X_train) == int(0.6 * n)
        assert len(split.X_calib) == int(0.2 * n)
        assert len(split.X_test) == n - len(split.X_train) - len(split.X_calib)

    def test_stratification_preserved(self, sample_data: pd.DataFrame):
        config = SplitConfig(random_state=42)
        split = stratified_split(sample_data, config)
        # Default rate should be similar across splits
        train_rate = split.y_train.mean()
        calib_rate = split.y_calib.mean()
        test_rate = split.y_test.mean()
        overall = sample_data["default_label"].mean()
        for rate in [train_rate, calib_rate, test_rate]:
            assert abs(rate - overall) < 0.02, f"Stratification failed: {rate:.4f} vs {overall:.4f}"

    def test_no_overlap(self, sample_data: pd.DataFrame):
        config = SplitConfig(random_state=42)
        split = stratified_split(sample_data, config)
        train_idx = set(split.X_train.index)
        calib_idx = set(split.X_calib.index)
        test_idx = set(split.X_test.index)
        assert train_idx.isdisjoint(calib_idx)
        assert train_idx.isdisjoint(test_idx)
        assert calib_idx.isdisjoint(test_idx)


class TestPreprocessing:
    """Tests for preprocessing."""

    def test_feature_columns(self, sample_data: pd.DataFrame):
        numeric, categorical = get_feature_columns(sample_data)
        # Should exclude target and true probability
        assert "default_label" not in numeric and "default_label" not in categorical
        assert "default_probability" not in numeric and "default_probability" not in categorical
        # Should have employment_type as categorical
        assert "employment_type" in categorical
        # Should have numeric features
        assert len(numeric) > 5

    def test_preprocessor_transform(self, sample_data: pd.DataFrame):
        numeric, categorical = get_feature_columns(sample_data)
        preprocessor = build_preprocessor(numeric, categorical)
        X = sample_data.drop(columns=["default_label", "default_probability"])
        X_trans = preprocessor.fit_transform(X)
        assert X_trans.shape[0] == len(sample_data)
        assert X_trans.shape[1] > 0
        # No NaN
        assert not np.isnan(X_trans).any()


class TestModels:
    """Tests for model definitions."""

    def test_all_models_present(self):
        config = ModelConfig()
        models = get_base_models(config)
        expected = ["LogisticRegression", "RandomForest", "GradientBoosting"]
        for m in expected:
            assert m in models
        # XGBoost and LightGBM may or may not be available
        assert len(models) >= 3


class TestMetrics:
    """Tests for metric computation."""

    def test_compute_metrics(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.4, 0.9])
        metrics = compute_metrics(y_true, y_prob)
        assert "brier" in metrics
        assert "logloss" in metrics
        assert "roc_auc" in metrics
        assert "pr_auc" in metrics
        assert all(0 <= v <= 1 for v in metrics.values() if v != metrics["logloss"])
        assert metrics["logloss"] >= 0

    def test_calibration_curve(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.4, 0.9])
        curve = calibration_curve_data(y_true, y_prob, n_bins=5)
        assert "bin_true" in curve
        assert "bin_pred" in curve
        assert "bin_count" in curve
        assert len(curve["bin_true"]) == 5

    def test_segment_metrics(self, sample_data: pd.DataFrame):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        numeric, categorical = get_feature_columns(sample_data)
        preprocessor = build_preprocessor(numeric, categorical)

        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(random_state=42, max_iter=500)),
        ])

        split = stratified_split(sample_data, SplitConfig(random_state=1))
        pipe.fit(split.X_train, split.y_train)
        p_calib = pipe.predict_proba(split.X_calib)[:, 1]

        seg = segment_metrics(split.X_calib, split.y_calib.values, p_calib, ["employment_type"])
        assert "employment_type" in seg
        assert len(seg["employment_type"]) > 0


class TestTraining:
    """Integration tests for training pipeline."""

    def test_train_and_evaluate_runs(self, sample_data: pd.DataFrame):
        """Smoke test: training runs without error."""
        config = ModelConfig(
            rf_n_estimators=50,
            gb_n_estimators=30,
            xgb_n_estimators=30 if __import__("importlib").import_module("sys").modules.get("xgboost") else 0,
            lgb_n_estimators=30 if __import__("importlib").import_module("sys").modules.get("lightgbm") else 0,
        )
        # Use smaller data for speed
        small_data = sample_data.sample(2000, random_state=42)
        results = train_and_evaluate(small_data, model_config=config, calibrate=False)
        assert len(results) >= 3  # at least LR, RF, GB
        for name, r in results.items():
            assert r.brier_calib >= 0
            assert r.roc_auc_calib >= 0.5

    def test_select_best_model(self, sample_data: pd.DataFrame):
        config = ModelConfig(rf_n_estimators=50, gb_n_estimators=30)
        small_data = sample_data.sample(2000, random_state=42)
        results = train_and_evaluate(small_data, model_config=config, calibrate=False)
        best_name, best = select_best_model(results, primary="brier")
        assert best_name in results
        assert best.brier_calib == min(r.brier_calib for r in results.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])