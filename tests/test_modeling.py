"""Tests for modeling module per S9."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fcr.modeling.train import (
    HAS_LGB,
    HAS_XGB,
    CalibratedCreditModel,
    ModelConfig,
    SplitConfig,
    build_preprocessor,
    calibrate_and_select,
    calibration_curve_data,
    compute_metrics,
    fit_minibatch_logistic,
    get_base_models,
    get_feature_columns,
    print_summary_table,
    run_training_protocol,
    segment_metrics,
    select_best_model,
    stratified_split,
    training_run_to_report,
)
from sklearn.pipeline import Pipeline


@pytest.fixture(scope="session")
def sample_data() -> pd.DataFrame:
    """Small dataset for testing."""
    from src.fcr.data.generator import GeneratorConfig, generate_synthetic_data

    config = GeneratorConfig(n_samples=4000, random_seed=999)
    return generate_synthetic_data(config)


def fast_model_config() -> ModelConfig:
    return ModelConfig(
        lr_epochs=4,
        lr_batch_size=128,
        rf_n_estimators=15,
        rf_min_samples_leaf=20,
        gb_n_estimators=20,
        gb_early_stopping_rounds=5,
        xgb_n_estimators=20,
        xgb_early_stopping_rounds=5,
        lgb_n_estimators=20,
        lgb_early_stopping_rounds=5,
        calibration_folds=3,
        validation_fraction=0.1,
    )


class TestSplit:
    def test_split_sizes(self, sample_data: pd.DataFrame):
        config = SplitConfig(train_size=0.6, calib_size=0.2, test_size=0.2, random_state=42)
        split = stratified_split(sample_data, config)
        n = len(sample_data)
        assert len(split.X_train) == int(0.6 * n)
        assert len(split.X_calib) == int(0.2 * n)
        assert len(split.X_test) == n - len(split.X_train) - len(split.X_calib)

    def test_stratification_preserved(self, sample_data: pd.DataFrame):
        split = stratified_split(sample_data, SplitConfig(random_state=42))
        overall = sample_data["default_label"].mean()
        for rate in [split.y_train.mean(), split.y_calib.mean(), split.y_test.mean()]:
            assert abs(rate - overall) < 0.02

    def test_no_overlap(self, sample_data: pd.DataFrame):
        split = stratified_split(sample_data, SplitConfig(random_state=42))
        train_idx = set(split.X_train.index)
        calib_idx = set(split.X_calib.index)
        test_idx = set(split.X_test.index)
        assert train_idx.isdisjoint(calib_idx)
        assert train_idx.isdisjoint(test_idx)
        assert calib_idx.isdisjoint(test_idx)
        assert len(train_idx | calib_idx | test_idx) == len(sample_data)


class TestPreprocessing:
    def test_feature_columns(self, sample_data: pd.DataFrame):
        numeric, categorical = get_feature_columns(sample_data)
        assert "default_label" not in numeric + categorical
        assert "default_probability" not in numeric + categorical
        assert "employment_type" in categorical
        assert len(numeric) > 5

    def test_preprocessor_transform(self, sample_data: pd.DataFrame):
        numeric, categorical = get_feature_columns(sample_data)
        preprocessor = build_preprocessor(numeric, categorical)
        X = sample_data.drop(columns=["default_label", "default_probability"])
        X_trans = preprocessor.fit_transform(X)
        assert X_trans.shape[0] == len(sample_data)
        assert X_trans.shape[1] > 0
        assert not np.isnan(X_trans).any()


class TestModels:
    def test_all_models_present(self):
        models = get_base_models(ModelConfig())
        expected = ["LogisticRegression", "RandomForest", "GradientBoosting"]
        if HAS_XGB:
            expected.append("XGBoost")
        if HAS_LGB:
            expected.append("LightGBM")
        assert sorted(models.keys()) == sorted(expected)

    def test_minibatch_logistic_trains_in_epochs(self, sample_data: pd.DataFrame):
        numeric, categorical = get_feature_columns(sample_data)
        preprocessor = build_preprocessor(numeric, categorical)
        X = sample_data.drop(columns=["default_label", "default_probability"])
        X_trans = np.asarray(preprocessor.fit_transform(X))
        y = sample_data["default_label"].to_numpy()
        config = fast_model_config()
        model, info = fit_minibatch_logistic(X_trans, y, config)
        assert info["training"] == "mini_batch_sgd"
        assert 1 <= info["epochs_run"] <= config.lr_epochs
        proba = model.predict_proba(X_trans)[:, 1]
        assert proba.shape == (len(sample_data),)
        assert np.all((proba >= 0) & (proba <= 1))


class TestMetrics:
    def test_compute_metrics(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.4, 0.9])
        metrics = compute_metrics(y_true, y_prob)
        assert set(metrics) == {"brier", "logloss", "roc_auc", "pr_auc"}
        for key in ("brier", "roc_auc", "pr_auc"):
            assert 0 <= metrics[key] <= 1
        assert metrics["logloss"] >= 0

    def test_calibration_curve(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.4, 0.9])
        curve = calibration_curve_data(y_true, y_prob, n_bins=5)
        assert "bin_true" in curve and "bin_pred" in curve
        assert "bin_count" in curve and "ece" in curve
        assert len(curve["bin_true"]) == 5
        assert 0 <= curve["ece"] <= 1

    def test_segment_metrics(self, sample_data: pd.DataFrame):
        from src.fcr.modeling.train import assign_segments, build_segment_bins

        split = stratified_split(sample_data, SplitConfig(random_state=1))
        edges, labels = build_segment_bins(split.X_train)
        segments = assign_segments(split.X_calib, edges, labels)
        y = split.y_calib.to_numpy()
        p = np.clip(y * 0.4 + 0.15, 0.05, 0.95)
        seg = segment_metrics(
            segments,
            y,
            p,
            ["employment_type", "income_band", "age_band"],
            min_size=10,
        )
        assert set(seg) == {"employment_type", "income_band", "age_band"}
        for col in seg:
            assert len(seg[col]) > 0
            for entry in seg[col].values():
                assert "brier" in entry and "ece" in entry and "calibration_gap" in entry


class TestCalibration:
    def test_calibration_compares_methods_with_cross_fitting(self, sample_data: pd.DataFrame):
        split = stratified_split(sample_data, SplitConfig(random_state=3))
        numeric, categorical = get_feature_columns(split.X_train)
        preprocessor = build_preprocessor(numeric, categorical)
        from sklearn.linear_model import LogisticRegression

        base = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(alpha=1.0, max_iter=200),
                ),
            ]
        )
        base.fit(split.X_train, split.y_train)
        config = ModelConfig(calibration_folds=3)
        calibrated, method, oof, comparison = calibrate_and_select(
            base, split.X_calib, split.y_calib.to_numpy(), config
        )
        assert isinstance(calibrated, CalibratedCreditModel)
        assert method in {"sigmoid", "isotonic"}
        assert set(comparison) == {"sigmoid", "isotonic"}
        assert len(oof) == len(split.X_calib)
        assert np.all((oof >= 0) & (oof <= 1))
        p = calibrated.predict_pd(split.X_calib)
        assert len(p) == len(split.X_calib)
        proba = calibrated.predict_proba(split.X_calib)
        assert np.allclose(proba.sum(axis=1), 1.0)


@pytest.fixture(scope="module")
def protocol_run(sample_data: pd.DataFrame):
    small = sample_data.sample(2400, random_state=42).reset_index(drop=True)
    return run_training_protocol(
        small,
        split_config=SplitConfig(random_state=42),
        model_config=fast_model_config(),
    )


class TestTrainingProtocol:
    def test_all_models_compared_and_selected(self, protocol_run):
        expected = ["LogisticRegression", "RandomForest", "GradientBoosting"]
        if HAS_XGB:
            expected.append("XGBoost")
        if HAS_LGB:
            expected.append("LightGBM")
        assert sorted(protocol_run.results) == sorted(expected)
        assert protocol_run.selected_name in protocol_run.results
        for r in protocol_run.results.values():
            assert 0 <= r.brier_calib <= 1
            assert 0.5 <= r.roc_auc_calib <= 1
            assert r.selected_calibration in {"sigmoid", "isotonic"}
            assert set(r.calibration_comparison) == {"sigmoid", "isotonic"}

    def test_selection_uses_calibration_brier(self, protocol_run):
        best_name, best = select_best_model(protocol_run.results, primary="brier")
        assert best_name == protocol_run.selected_name
        assert best.brier_calib == min(r.brier_calib for r in protocol_run.results.values())
        assert protocol_run.metrics_calib == best.metrics_calib

    def test_test_set_evaluated_once_for_selected_model(self, protocol_run):
        assert len(protocol_run.p_test) == len(protocol_run.split.X_test)
        assert len(protocol_run.y_test) == len(protocol_run.split.X_test)
        assert np.all((protocol_run.p_test >= 0) & (protocol_run.p_test <= 1))
        assert np.allclose(
            protocol_run.selected_model.predict_pd(protocol_run.split.X_test),
            protocol_run.p_test,
        )
        assert set(protocol_run.test_metrics) == {"brier", "logloss", "roc_auc", "pr_auc"}
        assert 0 <= protocol_run.test_metrics["brier"] <= 1
        assert 0.5 <= protocol_run.test_metrics["roc_auc"] <= 1
        assert "ece" in protocol_run.test_curve

    def test_segment_checks_present(self, protocol_run):
        for split_segments in (
            protocol_run.segment_metrics_calib,
            protocol_run.test_segment_metrics,
        ):
            assert set(split_segments) == {
                "employment_type",
                "income_band",
                "age_band",
            }
            for seg, values in split_segments.items():
                assert len(values) > 0, seg
                for entry in values.values():
                    assert "calibration_gap" in entry
                    assert "ece" in entry

    def test_report_is_json_serialisable(self, protocol_run):
        import json

        report = training_run_to_report(protocol_run)
        text = json.dumps(report)
        assert len(text) > 100
        assert report["selected_model"] == protocol_run.selected_name
        assert report["split_sizes"]["test"] == len(protocol_run.split.X_test)
        assert "test_metrics" in report
        assert "calibration_comparison" in report["models"][protocol_run.selected_name]

    def test_print_summary_table(self, protocol_run, capsys):
        print_summary_table(protocol_run.results)
        out = capsys.readouterr().out
        assert "MODEL COMPARISON" in out
        assert protocol_run.selected_name in out
