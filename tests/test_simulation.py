"""Tests for the T5 parametrized credit policy simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fcr.simulation.simulator import (
    EconomicConfig,
    PolicyDefaults,
    PolicySpec,
    PricingBand,
    SweepConfig,
    load_policy_portfolios,
    select_optimal_threshold,
    simulate_policy,
)


@pytest.fixture()
def portfolio() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "requested_amount": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "term_months": [12, 24, 36, 12, 24],
            "interest_rate": [0.12, 0.12, 0.12, 0.12, 0.12],
            "default_label": [0, 0, 1, 0, 1],
            "pd": [0.05, 0.10, 0.20, 0.30, 0.15],
            "employment_type": [
                "full_time",
                "part_time",
                "unemployed",
                "full_time",
                "retired",
            ],
            "income": [40000.0, 25000.0, 10000.0, 50000.0, 28000.0],
            "age": [25, 35, 45, 55, 65],
            "income_band": ["Q2", "Q1", "Q3", "Q5", "Q4"],
            "age_band": ["18-30", "30-40", "40-50", "50-60", "60-75"],
        }
    )


@pytest.fixture()
def economy() -> EconomicConfig:
    return EconomicConfig()


def test_economic_config_defaults_match_s5():
    econ = EconomicConfig()
    assert econ.lgd == pytest.approx(0.70)
    assert econ.recovery_rate == pytest.approx(0.30)
    assert econ.origination_cost_rate == pytest.approx(0.01)
    assert econ.review_cost_rate == pytest.approx(0.005)
    assert econ.review_sensitivity == pytest.approx(0.70)
    assert econ.review_specificity == pytest.approx(0.70)


def test_policy_defaults_match_s11():
    defaults = PolicyDefaults()
    assert defaults.review_band_half_width == pytest.approx(0.05)
    assert defaults.pricing_enabled is False


def test_economic_config_validation():
    with pytest.raises(ValueError):
        EconomicConfig(lgd=1.2)
    with pytest.raises(ValueError):
        EconomicConfig(origination_cost_rate=-0.01)
    with pytest.raises(ValueError):
        EconomicConfig(review_sensitivity=1.5)
    with pytest.raises(ValueError):
        EconomicConfig(pricing_bands=(PricingBand(0.5, 0.0),))
    with pytest.raises(ValueError):
        EconomicConfig(
            pricing_bands=(PricingBand(0.20, 0.0), PricingBand(0.10, 0.01), PricingBand(1.0, 0.02))
        )


def test_policy_spec_validation():
    with pytest.raises(ValueError):
        PolicySpec(kind="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PolicySpec(threshold=1.1)
    with pytest.raises(ValueError):
        PolicySpec(kind="review_band", lower_threshold=0.3, upper_threshold=0.2)


def test_approve_all_exact_economics(portfolio, economy):
    result = simulate_policy(
        portfolio,
        PolicySpec(kind="approve_all"),
        economy,
    )
    s = result.summary
    assert s["approval_rate"] == pytest.approx(1.0)
    assert s["rejected_rate"] == pytest.approx(0.0)
    assert s["review_rate"] == pytest.approx(0.0)
    assert s["total_interest"] == pytest.approx(1080.0)
    assert s["total_losses"] == pytest.approx(5600.0)
    assert s["total_origination_cost"] == pytest.approx(150.0)
    assert s["total_review_cost"] == pytest.approx(0.0)
    assert s["total_profit"] == pytest.approx(-4670.0)
    assert s["profit_per_applicant"] == pytest.approx(-934.0)
    assert np.all(result.approved_mask)
    assert not np.any(result.reviewed_mask)
    assert not np.any(result.rejected_mask)


def test_threshold_policy_exact_economics(portfolio, economy):
    result = simulate_policy(
        portfolio,
        PolicySpec(kind="threshold", threshold=0.10),
        economy,
    )
    s = result.summary
    # Approves pd <= 0.10: applicants 0 and 1, both pay.
    assert result.approved_mask.tolist() == [True, True, False, False, False]
    assert s["n_approved"] == 2
    assert s["approval_rate"] == pytest.approx(0.4)
    assert s["rejected_rate"] == pytest.approx(0.6)
    assert s["total_interest"] == pytest.approx(600.0)
    assert s["total_losses"] == pytest.approx(0.0)
    assert s["total_origination_cost"] == pytest.approx(30.0)
    assert s["total_profit"] == pytest.approx(570.0)


def test_review_band_exact_economics_with_perfect_review(portfolio):
    economy = EconomicConfig(review_sensitivity=1.0, review_specificity=1.0)
    result = simulate_policy(
        portfolio,
        PolicySpec(
            kind="review_band",
            lower_threshold=0.10,
            upper_threshold=0.20,
        ),
        economy,
    )
    s = result.summary
    # Direct approve: idx 0. Review: idx 1 (good), 2 (bad), 4 (bad). Reject: idx 3.
    assert result.approved_mask.tolist() == [True, True, False, False, False]
    assert result.reviewed_mask.tolist() == [False, True, True, False, True]
    assert result.rejected_mask.tolist() == [False, False, True, True, True]
    assert s["approval_rate"] == pytest.approx(0.4)
    assert s["review_rate"] == pytest.approx(0.6)
    assert s["rejected_rate"] == pytest.approx(0.6)
    assert s["auto_approve_rate"] == pytest.approx(0.2)
    assert s["approved_via_review_rate"] == pytest.approx(0.2)
    assert s["total_interest"] == pytest.approx(600.0)
    assert s["total_losses"] == pytest.approx(0.0)
    assert s["total_origination_cost"] == pytest.approx(30.0)
    # Review cost applies to all reviewed: 2000 + 3000 + 5000 = 10000 * 0.5%.
    assert s["total_review_cost"] == pytest.approx(50.0)
    assert s["total_profit"] == pytest.approx(520.0)


def test_review_extreme_sensitivity_and_specificity(portfolio):
    reject_all_review = simulate_policy(
        portfolio,
        PolicySpec(
            kind="review_band",
            lower_threshold=0.10,
            upper_threshold=0.20,
        ),
        EconomicConfig(review_sensitivity=1.0, review_specificity=0.0),
    )
    # Review rejects everyone in the band (idx 1, 2, 4): only direct approve idx 0.
    assert reject_all_review.approved_mask.tolist() == [True, False, False, False, False]


def test_review_simulation_is_reproducible(portfolio):
    spec = PolicySpec(
        kind="review_band",
        lower_threshold=0.10,
        upper_threshold=0.20,
        random_state=7,
    )
    r1 = simulate_policy(portfolio, spec, EconomicConfig())
    r2 = simulate_policy(portfolio, spec, EconomicConfig())
    assert np.array_equal(r1.approved_mask, r2.approved_mask)
    assert r1.summary == r2.summary


def test_risk_based_pricing_changes_interest_only(portfolio, economy):
    baseline = simulate_policy(
        portfolio,
        PolicySpec(kind="threshold", threshold=1.0, pricing_enabled=False),
        economy,
    )
    priced = simulate_policy(
        portfolio,
        PolicySpec(kind="threshold", threshold=1.0, pricing_enabled=True),
        economy,
    )
    # Paying applicants: idx 0 pd .05 +0%, idx 1 pd .10 +2%, idx 3 pd .30 +10%.
    expected_interest = (
        1000.0 * 0.12 * 1.0
        + 2000.0 * 0.14 * 2.0
        + 4000.0 * 0.22 * 1.0
    )
    assert priced.summary["total_interest"] == pytest.approx(expected_interest)
    assert priced.summary["total_losses"] == pytest.approx(baseline.summary["total_losses"])
    assert priced.summary["total_profit"] > baseline.summary["total_profit"]
    assert np.allclose(priced.approved_mask, baseline.approved_mask)


def test_sweep_selects_profit_maximizing_threshold_on_given_portfolio(portfolio, economy):
    sweep = select_optimal_threshold(
        portfolio,
        economy=economy,
        sweep_config=SweepConfig(threshold_min=0.0, threshold_max=1.0, n_steps=11),
    )
    assert sweep.best_threshold == pytest.approx(0.10)
    assert sweep.best_profit == pytest.approx(570.0)
    assert sweep.profits.max() == pytest.approx(sweep.best_profit)
    assert len(sweep.thresholds) == 11
    assert len(sweep.profits) == 11
    assert len(sweep.approval_rates) == 11
    assert sweep.best_result.summary["total_profit"] == pytest.approx(570.0)


def test_segment_distribution_sums_and_fields(portfolio, economy):
    result = simulate_policy(
        portfolio,
        PolicySpec(kind="threshold", threshold=0.10),
        economy,
    )
    seg = result.segment_distribution
    assert set(seg) == {"employment_type", "income_band", "age_band"}
    emp = seg["employment_type"]
    assert emp["full_time"]["count"] == 2
    assert emp["full_time"]["approved_count"] == 1
    assert emp["full_time"]["approval_rate"] == pytest.approx(0.5)
    assert sum(v["approved_count"] for v in emp.values()) == result.summary["n_approved"]
    assert sum(v["profit"] for v in emp.values()) == pytest.approx(
        result.summary["total_profit"]
    )
    for values in seg.values():
        assert sum(v["share_of_approved"] for v in values.values()) == pytest.approx(1.0)


def test_simulate_policy_validates_missing_columns(portfolio, economy):
    with pytest.raises(ValueError):
        simulate_policy(portfolio.drop(columns=["requested_amount"]), economy=economy)
    with pytest.raises(ValueError):
        simulate_policy(portfolio.iloc[0:0], economy=economy)


def test_load_policy_portfolios_joins_predictions_and_segments(tmp_path):
    df = pd.DataFrame(
        {
            "age": [25, 35, 45, 55, 65, 28],
            "employment_type": ["full_time"] * 6,
            "income": [20000.0, 30000.0, 40000.0, 50000.0, 60000.0, 25000.0],
            "requested_amount": [5000.0] * 6,
            "term_months": [12] * 6,
            "interest_rate": [0.12] * 6,
            "default_label": [0, 1, 0, 1, 0, 0],
        }
    )
    dataset_path = tmp_path / "data.parquet"
    df.to_parquet(dataset_path, index=False)
    preds = pd.DataFrame(
        {
            "row_index": [0, 1, 2, 3, 4, 5],
            "split": ["calib"] * 3 + ["test"] * 3,
            "y_true": [0, 1, 0, 1, 0, 0],
            "pd": [0.05, 0.20, 0.10, 0.15, 0.30, 0.08],
        }
    )
    pred_path = tmp_path / "preds.parquet"
    preds.to_parquet(pred_path, index=False)
    segment_bins = {
        "income_edges": [20000.0, 30000.0, 60000.0],
        "income_labels": ["Q1", "Q2"],
        "age_bins": [18, 30, 40, 50, 60, 76],
        "age_labels": ["18-30", "30-40", "40-50", "50-60", "60-75"],
    }
    portfolios = load_policy_portfolios(
        str(dataset_path), str(pred_path), segment_bins
    )
    assert set(portfolios) == {"calib", "test"}
    assert len(portfolios["calib"]) == 3
    assert len(portfolios["test"]) == 3
    assert "income_band" in portfolios["calib"].columns
    assert "age_band" in portfolios["calib"].columns
    assert portfolios["test"]["pd"].tolist() == [0.15, 0.30, 0.08]
    assert portfolios["test"]["default_label"].tolist() == [1, 0, 0]
