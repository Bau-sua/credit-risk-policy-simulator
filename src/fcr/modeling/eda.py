"""Exploratory data analysis for the synthetic credit-risk dataset (T4)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from src.fcr.modeling.train import age_band_labels, assign_segments, build_segment_bins


def _json_number(value: float) -> float:
    return float(value)


def _describe_numeric(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    summary = df[columns].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    return {
        col: {stat: _json_number(val) for stat, val in row.items()}
        for col, row in summary.iterrows()
    }


def build_eda_report(df: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-serialisable EDA report for the dataset."""
    required = {"age", "employment_type", "income", "default_label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for EDA: {sorted(missing)}")

    numeric_cols = [
        col for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and col not in {"default_label", "default_probability"}
    ]

    income_edges, income_labels = build_segment_bins(df)
    segments = assign_segments(df, income_edges, income_labels)

    def default_by(series: pd.Series) -> dict[str, dict[str, float]]:
        grouped = df.groupby(series, observed=True)["default_label"].agg(["count", "mean"])
        return {
            str(idx): {"count": int(row["count"]), "default_rate": _json_number(row["mean"])}
            for idx, row in grouped.iterrows()
        }

    correlations = {}
    for col in numeric_cols:
        correlations[col] = {
            "pearson_default_label": _json_number(df[col].corr(df["default_label"])),
        }
        if "default_probability" in df.columns:
            correlations[col]["pearson_default_probability"] = _json_number(
                df[col].corr(df["default_probability"])
            )

    report: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "default_rate": _json_number(df["default_label"].mean()),
        "numeric_summary": _describe_numeric(df, numeric_cols),
        "correlations": correlations,
        "default_by_employment_type": default_by(df["employment_type"]),
        "default_by_age_band": default_by(segments["age_band"]),
        "default_by_income_band": default_by(segments["income_band"]),
        "segment_bins": {
            "income_edges": [float(x) for x in income_edges],
            "income_labels": list(income_labels),
            "age_band_labels": age_band_labels(),
        },
    }

    if "employment_type" in df.columns:
        report["employment_type_counts"] = {
            str(k): int(v) for k, v in df["employment_type"].value_counts().items()
        }

    if "default_probability" in df.columns:
        report["latent_default_probability"] = {
            "mean": float(df["default_probability"].mean()),
            "std": float(df["default_probability"].std()),
            "min": float(df["default_probability"].min()),
            "max": float(df["default_probability"].max()),
        }
        report["leakage_checks"] = {
            "interest_rate_vs_default_probability": float(
                df["interest_rate"].corr(df["default_probability"])
            ),
            "interest_rate_vs_default_label": float(
                df["interest_rate"].corr(df["default_label"])
            ),
            "age_vs_default_probability": float(df["age"].corr(df["default_probability"])),
        }

    return report


def eda_report_to_json(report: dict[str, Any]) -> str:
    """Serialise an EDA report deterministically."""
    import json

    return json.dumps(report, indent=2, sort_keys=True)
