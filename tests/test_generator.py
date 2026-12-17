"""
Invariant tests for synthetic data generator.

Tests per S2, S6, S7:
- Distribution checks (ranges, types, missing values)
- Correlation structure (age → tenure, employment → income, income → amount/dti)
- Default rate ≈ 14% target
- Fairness: age has no direct effect (only via correlations)
- No sensitive attributes or discriminatory proxies
- interest_rate not in latent risk (no leakage)
"""

import numpy as np
import pandas as pd
import pytest

from src.fcr.data.generator import GeneratorConfig, generate_synthetic_data


@pytest.fixture(scope="session")
def synthetic_data() -> pd.DataFrame:
    """Generate test dataset once per session."""
    config = GeneratorConfig(n_samples=50_000, random_seed=123)
    return generate_synthetic_data(config)


class TestBasicStructure:
    """Basic structure and completeness tests."""

    def test_row_count(self, synthetic_data: pd.DataFrame):
        assert len(synthetic_data) == 50_000

    def test_columns_present(self, synthetic_data: pd.DataFrame):
        expected_cols = {
            "age", "employment_type", "income", "work_tenure_years", "credit_tenure_years",
            "requested_amount", "debt_to_income", "payment_history", "prior_defaults",
            "term_months", "interest_rate", "default_label", "default_probability"
        }
        assert set(synthetic_data.columns) == expected_cols

    def test_no_missing_values(self, synthetic_data: pd.DataFrame):
        assert synthetic_data.isnull().sum().sum() == 0

    def test_dtypes(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["age"].dtype in (np.int64, np.int32)
        assert pd.api.types.is_string_dtype(synthetic_data["employment_type"])
        assert np.issubdtype(synthetic_data["income"].dtype, np.floating)
        assert synthetic_data["default_label"].dtype in (np.int64, np.int32)
        assert np.issubdtype(synthetic_data["default_probability"].dtype, np.floating)


class TestDistributions:
    """Marginal distribution checks."""

    def test_age_range(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["age"].between(18, 75).all()

    def test_employment_types(self, synthetic_data: pd.DataFrame):
        valid = {"full_time", "part_time", "self_employed", "unemployed", "retired"}
        assert set(synthetic_data["employment_type"].unique()) == valid

    def test_income_positive(self, synthetic_data: pd.DataFrame):
        assert (synthetic_data["income"] > 0).all()

    def test_work_tenure_nonnegative(self, synthetic_data: pd.DataFrame):
        assert (synthetic_data["work_tenure_years"] >= 0).all()

    def test_credit_tenure_nonnegative(self, synthetic_data: pd.DataFrame):
        assert (synthetic_data["credit_tenure_years"] >= 0).all()

    def test_requested_amount_positive(self, synthetic_data: pd.DataFrame):
        assert (synthetic_data["requested_amount"] > 0).all()

    def test_debt_to_income_range(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["debt_to_income"].between(0, 1.5).all()

    def test_payment_history_range(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["payment_history"].between(0, 5).all()

    def test_prior_defaults_binary(self, synthetic_data: pd.DataFrame):
        assert set(synthetic_data["prior_defaults"].unique()) == {0, 1}

    def test_term_months_valid(self, synthetic_data: pd.DataFrame):
        valid_terms = {12, 24, 36, 48, 60, 72}
        assert set(synthetic_data["term_months"].unique()).issubset(valid_terms)

    def test_interest_rate_range(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["interest_rate"].between(0.05, 0.20).all()

    def test_default_label_binary(self, synthetic_data: pd.DataFrame):
        assert set(synthetic_data["default_label"].unique()) == {0, 1}

    def test_default_probability_range(self, synthetic_data: pd.DataFrame):
        assert synthetic_data["default_probability"].between(0, 1).all()


class TestCorrelations:
    """Correlation structure tests per S7."""

    def test_age_limits_work_tenure(self, synthetic_data: pd.DataFrame):
        """Work tenure cannot exceed (age - 18) * 0.8 approximately."""
        max_allowed = (synthetic_data["age"] - 18) * 0.85  # small tolerance
        violations = (synthetic_data["work_tenure_years"] > max_allowed).sum()
        assert violations == 0, f"{violations} samples have work_tenure > (age-18)*0.8"

    def test_age_limits_credit_tenure(self, synthetic_data: pd.DataFrame):
        """Credit tenure cannot exceed (age - 18)."""
        max_allowed = synthetic_data["age"] - 18
        violations = (synthetic_data["credit_tenure_years"] > max_allowed).sum()
        assert violations == 0, f"{violations} samples have credit_tenure > age-18"

    def test_employment_influences_income(self, synthetic_data: pd.DataFrame):
        """Income differs significantly by employment type."""
        income_by_emp = synthetic_data.groupby("employment_type")["income"].median()
        # full_time should earn more than part_time
        assert income_by_emp["full_time"] > income_by_emp["part_time"]
        # self_employed typically higher variance but median > part_time
        assert income_by_emp["self_employed"] > income_by_emp["part_time"]
        # unemployed lowest
        assert income_by_emp["unemployed"] == income_by_emp.min()

    def test_income_influences_requested_amount(self, synthetic_data: pd.DataFrame):
        """Requested amount correlates with income."""
        corr = synthetic_data["income"].corr(synthetic_data["requested_amount"])
        assert corr > 0.5, f"income-amount correlation {corr:.3f} too low"

    def test_income_influences_debt_ratio(self, synthetic_data: pd.DataFrame):
        """Debt-to-income varies by employment type (proxy for income stability)."""
        dti_by_emp = synthetic_data.groupby("employment_type")["debt_to_income"].median()
        # unemployed should have higher DTI
        assert dti_by_emp["unemployed"] > dti_by_emp["full_time"]

    def test_work_credit_tenure_correlation(self, synthetic_data: pd.DataFrame):
        """Work and credit tenure positively correlated."""
        corr = synthetic_data["work_tenure_years"].corr(synthetic_data["credit_tenure_years"])
        assert corr > 0.3, f"work-credit tenure correlation {corr:.3f} too low"

    def test_debt_ratio_correlates_payment_history(self, synthetic_data: pd.DataFrame):
        """Higher debt ratio → more delinquencies."""
        corr = synthetic_data["debt_to_income"].corr(synthetic_data["payment_history"])
        assert corr > 0.1, f"debt_ratio-payment_history correlation {corr:.3f} too low"


class TestDefaultRate:
    """Default rate target tests."""

    def test_default_rate_near_target(self, synthetic_data: pd.DataFrame):
        """Global default rate ≈ 14% (within 1.5pp tolerance)."""
        rate = synthetic_data["default_label"].mean()
        assert 0.125 <= rate <= 0.155, f"Default rate {rate:.4f} outside [12.5%, 15.5%]"

    def test_default_rate_by_segment(self, synthetic_data: pd.DataFrame):
        """Default rate varies by segment but not extremely."""
        rate_by_emp = synthetic_data.groupby("employment_type")["default_label"].mean()
        # All segments should have some defaults and some non-defaults
        assert (rate_by_emp > 0.01).all()
        assert (rate_by_emp < 0.5).all()


class TestFairness:
    """Fairness checks per S6."""

    def test_age_no_direct_effect(self, synthetic_data: pd.DataFrame):
        """Age should not have direct predictive power after controlling for correlated vars.
        
        This is a soft check: age correlates with default via tenure, income, etc.,
        but the latent risk function has no direct age term.
        """
        # Simple check: age-default correlation should be explainable by mediated paths
        # We check that age alone isn't a strong predictor (AUC ~0.55-0.65 max)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(synthetic_data["default_label"], synthetic_data["age"])
        assert auc < 0.70, f"Age AUC {auc:.3f} suggests direct effect (should be mediated only)"

    def test_no_sensitive_attributes(self, synthetic_data: pd.DataFrame):
        """No protected attributes in dataset."""
        sensitive_keywords = ["gender", "sex", "race", "ethnicity", "religion", "nationality",
                              "disability", "marital", "sexual", "pregnancy"]
        cols = [c.lower() for c in synthetic_data.columns]
        for kw in sensitive_keywords:
            assert not any(kw in c for c in cols), f"Potential sensitive attribute: {kw}"

    def test_no_discriminatory_proxies(self, synthetic_data: pd.DataFrame):
        """No obvious discriminatory proxies (e.g., zip code, name)."""
        proxy_keywords = ["zip", "postal", "address", "name", "surname"]
        cols = [c.lower() for c in synthetic_data.columns]
        for kw in proxy_keywords:
            assert not any(kw in c for c in cols), f"Potential proxy: {kw}"


class TestNoLeakage:
    """Leakage prevention tests."""

    def test_interest_rate_not_in_latent_risk(self, synthetic_data: pd.DataFrame):
        """interest_rate should not predict default_label beyond chance when latent vars known.
        
        Since interest_rate is NOT in the latent risk function, it should have
        near-zero partial correlation with default after controlling for the true drivers.
        """
        # Regress default on all latent drivers + interest_rate
        # interest_rate coefficient should be ~0
        from sklearn.linear_model import LogisticRegression
        
        features = [
            "debt_to_income", "requested_amount", "income", "payment_history",
            "prior_defaults", "term_months", "work_tenure_years", "credit_tenure_years",
            "employment_type"  # will be encoded
        ]
        # We can't easily test partial correlation without the true latent vars
        # But we can verify interest_rate is independent of default_probability (the true PD)
        corr = synthetic_data["interest_rate"].corr(synthetic_data["default_probability"])
        assert abs(corr) < 0.05, f"interest_rate correlates with true PD: {corr:.4f} (leakage!)"

    def test_default_probability_calibrated(self, synthetic_data: pd.DataFrame):
        """default_probability should be well-calibrated (it's the true generative PD)."""
        # Bin by predicted probability and check observed rate
        bins = pd.qcut(synthetic_data["default_probability"], q=10, duplicates="drop")
        cal = synthetic_data.groupby(bins).agg(
            pred=("default_probability", "mean"),
            obs=("default_label", "mean"),
            n=("default_label", "count")
        )
        # Calibration error should be small since it's the true generative PD
        max_err = (cal["pred"] - cal["obs"]).abs().max()
        assert max_err < 0.03, f"Max calibration error {max_err:.4f} too high"


class TestReproducibility:
    """Reproducibility tests."""

    def test_same_seed_same_data(self):
        """Same seed produces identical data."""
        config = GeneratorConfig(n_samples=1000, random_seed=999)
        df1 = generate_synthetic_data(config)
        df2 = generate_synthetic_data(config)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seed_different_data(self):
        """Different seeds produce different data."""
        config1 = GeneratorConfig(n_samples=1000, random_seed=111)
        config2 = GeneratorConfig(n_samples=1000, random_seed=222)
        df1 = generate_synthetic_data(config1)
        df2 = generate_synthetic_data(config2)
        # At least default labels should differ
        assert not (df1["default_label"] == df2["default_label"]).all()


class TestConfigurability:
    """Test that config parameters work."""

    def test_custom_sample_size(self):
        config = GeneratorConfig(n_samples=10_000, random_seed=1)
        df = generate_synthetic_data(config)
        assert len(df) == 10_000

    def test_custom_target_rate(self):
        config = GeneratorConfig(n_samples=20_000, target_default_rate=0.20, random_seed=1)
        df = generate_synthetic_data(config)
        rate = df["default_label"].mean()
        assert 0.175 <= rate <= 0.225, f"Custom target rate failed: {rate:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])