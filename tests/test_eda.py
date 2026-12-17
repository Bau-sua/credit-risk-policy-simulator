"""Tests for the T4 EDA report."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.fcr.modeling.eda import build_eda_report, eda_report_to_json


@pytest.fixture(scope="module")
def small_df() -> pd.DataFrame:
    from src.fcr.data.generator import GeneratorConfig, generate_synthetic_data

    return generate_synthetic_data(GeneratorConfig(n_samples=3000, random_seed=123))


def test_eda_report_has_core_sections(small_df: pd.DataFrame):
    report = build_eda_report(small_df)
    assert report["rows"] == len(small_df)
    assert abs(report["default_rate"] - small_df["default_label"].mean()) < 1e-12
    assert report["missing_values"]["age"] == 0
    assert "full_time" in report["default_by_employment_type"]
    assert all(
        "default_rate" in entry
        for entry in report["default_by_employment_type"].values()
    )
    assert "18-30" in report["segment_bins"]["age_band_labels"]
    assert len(report["default_by_income_band"]) >= 2
    assert "income" in report["numeric_summary"]
    assert "leakage_checks" in report


def test_eda_report_json_serialisable(small_df: pd.DataFrame):
    report = build_eda_report(small_df)
    text = eda_report_to_json(report)
    parsed = json.loads(text)
    assert parsed["rows"] == len(small_df)
    assert isinstance(parsed["correlations"], dict)
