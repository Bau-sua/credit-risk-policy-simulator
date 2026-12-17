"""Tests for the T6 Streamlit app service and UI smoke test."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.fcr.app.i18n import DEFAULT_LANGUAGE, LIMITATIONS, TEXTS
from src.fcr.app.service import (
    POLICY_KEYS,
    build_policy_comparison,
    load_app_state,
    segment_table,
    simulate_selected_policy,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def state():
    return load_app_state(ROOT)


def test_load_app_state_defaults_from_t4_t5(state):
    assert len(state.calib) == 40000
    assert len(state.test) == 40000
    assert state.selected_model_name == "LightGBM"
    assert state.selected_calibration == "sigmoid"
    assert state.t_star == pytest.approx(0.33)
    assert state.review_lower == pytest.approx(0.28)
    assert state.review_upper == pytest.approx(0.38)
    assert state.review_half_width == pytest.approx(0.05)
    assert state.economy.lgd == pytest.approx(0.70)
    assert {"employment_type", "income_band", "age_band"}.issubset(state.test.columns)


def test_threshold_policy_matches_t5_test_report(state):
    result = simulate_selected_policy(
        state,
        kind="threshold",
        threshold=state.t_star,
        lower_threshold=state.review_lower,
        upper_threshold=state.review_upper,
        pricing_enabled=False,
    )
    expected = state.t5_report["test_policies"]["threshold_t_star"]["summary"]
    assert result.summary["total_profit"] == pytest.approx(expected["total_profit"])
    assert result.summary["approval_rate"] == pytest.approx(expected["approval_rate"])
    assert result.summary["total_interest"] == pytest.approx(expected["total_interest"])


def test_review_band_matches_t5_test_report(state):
    result = simulate_selected_policy(
        state,
        kind="review_band",
        threshold=state.t_star,
        lower_threshold=state.review_lower,
        upper_threshold=state.review_upper,
        pricing_enabled=False,
    )
    expected = state.t5_report["test_policies"]["review_band"]["summary"]
    assert result.summary["total_profit"] == pytest.approx(expected["total_profit"])
    assert result.summary["approval_rate"] == pytest.approx(expected["approval_rate"])
    assert result.summary["review_rate"] == pytest.approx(expected["review_rate"])


def test_pricing_variant_matches_t5_test_report(state):
    comparison = build_policy_comparison(
        state,
        threshold=state.t_star,
        lower_threshold=state.review_lower,
        upper_threshold=state.review_upper,
    )
    assert set(comparison) == set(POLICY_KEYS)
    expected = state.t5_report["test_policies"]["risk_pricing_variant"]["summary"]
    assert comparison["risk_pricing"].summary["total_profit"] == pytest.approx(
        expected["total_profit"]
    )
    assert comparison["approve_all"].summary["approval_rate"] == pytest.approx(1.0)
    assert comparison["threshold"].summary["total_profit"] < (
        comparison["risk_pricing"].summary["total_profit"]
    )


def test_segment_table_rows_match_distribution(state):
    result = simulate_selected_policy(
        state,
        kind="threshold",
        threshold=state.t_star,
        lower_threshold=state.review_lower,
        upper_threshold=state.review_upper,
        pricing_enabled=False,
    )
    for segment_col in ("employment_type", "income_band", "age_band"):
        df = segment_table(result, segment_col)
        assert not df.empty
        assert df["count"].sum() == result.summary["n_applicants"]
        assert "profit" in df.columns

    df = segment_table(result, "employment_type")
    assert df["profit"].sum() == pytest.approx(result.summary["total_profit"])


def test_invalid_band_raises(state):
    with pytest.raises(ValueError):
        simulate_selected_policy(
            state,
            kind="review_band",
            threshold=state.t_star,
            lower_threshold=0.4,
            upper_threshold=0.3,
            pricing_enabled=False,
        )


def test_translations_have_same_keys_and_english_default():
    assert DEFAULT_LANGUAGE == "en"
    assert set(TEXTS["en"]) == set(TEXTS["es"])
    assert len(LIMITATIONS["en"]) == len(LIMITATIONS["es"]) > 0


def test_streamlit_app_defaults_to_english_and_switches_to_spanish():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Credit Risk — Loan Approval Policy Simulator"
    assert at.radio[0].options == ["English", "Español"]
    assert at.radio[0].value == "English"
    assert len(at.slider) >= 6
    assert at.slider[0].value == pytest.approx(0.33)
    assert at.slider[1].value == pytest.approx(0.28)
    assert at.slider[2].value == pytest.approx(0.38)
    assert at.toggle[0].value is False
    assert len(at.metric) >= 12
    assert any(metric.label == "Estimated profit" for metric in at.metric)

    # Change the threshold and rerun: the app must keep working and update metrics.
    at.slider[0].set_value(0.10).run()
    assert not at.exception
    assert at.slider[0].value == pytest.approx(0.10)
    assert len(at.metric) >= 12

    # Switch the language to Spanish and rerun: all main labels must update.
    at.radio[0].set_value("Español").run()
    assert not at.exception
    assert at.title[0].value == "Credit Risk — Simulador de políticas de aprobación"
    assert at.radio[0].value == "Español"
    assert any(metric.label == "Ganancia estimada" for metric in at.metric)
    assert len(at.metric) >= 12

    # Back to English.
    at.radio[0].set_value("English").run()
    assert not at.exception
    assert at.title[0].value == "Credit Risk — Loan Approval Policy Simulator"
    assert any(metric.label == "Estimated profit" for metric in at.metric)
