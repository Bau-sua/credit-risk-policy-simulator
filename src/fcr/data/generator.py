"""
Synthetic credit risk data generator.

Generates correlated applicant data with a latent default probability function.
Specification per S2, S6, S7:
- 200k applicants, ~14% default rate target
- Ordered/correlated generation: age → work_tenure/credit_tenure; employment → income/stability; income → amount/debt_ratio
- Latent default probability increases with: debt_ratio, amount_to_income, payment_history, prior_defaults, term
- Latent default probability decreases with: employment_stability, work_tenure, credit_tenure
- Unobservable individual noise to avoid trivial separability
- interest_rate NOT in latent risk (avoids leakage); used only for loan economics
- payment_history: delinquencies in last 12 months
- Age has no direct effect on risk (only via correlations); fairness check by age band
- No sensitive attributes or discriminatory proxies
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic data generation. All parameters in one place - no magic numbers."""

    n_samples: int = 200_000
    target_default_rate: float = 0.14
    random_seed: int = 42

    # Age distribution (18-75)
    age_min: int = 18
    age_max: int = 75
    age_mean: float = 42.0
    age_std: float = 13.0

    # Employment type distribution
    employment_types: tuple[str, ...] = ("full_time", "part_time", "self_employed", "unemployed", "retired")
    employment_probs: tuple[float, ...] = (0.62, 0.10, 0.13, 0.08, 0.07)

    # Income by employment type (annual, in currency units)
    income_base: dict[str, float] = None  # set in __post_init__
    income_cv: float = 0.35  # coefficient of variation

    # Work tenure: capped by (age - 18), influenced by employment type
    max_work_tenure_factor: float = 0.8  # max tenure as fraction of (age - 18)

    # Credit tenure: capped by (age - 18), correlated with work tenure
    credit_tenure_correlation: float = 0.6

    # Requested amount: log-normal around income multiple
    amount_to_income_mean: float = 0.4  # mean requested_amount / income
    amount_to_income_cv: float = 0.3

    # Debt-to-income ratio
    dti_base_mean: float = 0.25
    dti_base_std: float = 0.12
    dti_employment_adjustment: dict[str, float] = None  # set in __post_init__

    # Payment history: delinquencies in last 12 months (0-5+)
    payment_history_lambda: float = 0.4  # Poisson rate for base

    # Prior defaults: binary, low probability
    prior_default_prob: float = 0.03

    # Loan term in months
    term_options: tuple[int, ...] = (12, 24, 36, 48, 60, 72)
    term_probs: tuple[float, ...] = (0.10, 0.20, 0.30, 0.20, 0.15, 0.05)

    # Interest rate (for pricing, NOT in latent risk)
    interest_rate_base: float = 0.12
    interest_rate_spread: float = 0.06

    # Latent risk function coefficients (log-odds scale)
    # All coefficients positive = increase risk, negative = decrease risk
    coef_intercept: float = -2.5  # calibrated to hit ~14% default rate
    coef_debt_ratio: float = 3.0
    coef_amount_to_income: float = 1.8
    coef_payment_history: float = 0.7
    coef_prior_defaults: float = 1.5
    coef_term_months: float = 0.008  # per month
    coef_employment_stability: float = -0.8
    coef_work_tenure: float = -0.02  # per year
    coef_credit_tenure: float = -0.015  # per year
    coef_noise_scale: float = 0.8  # unobservable individual noise

    def __post_init__(self) -> None:
        if self.income_base is None:
            object.__setattr__(self, "income_base", {
                "full_time": 45_000,
                "part_time": 22_000,
                "self_employed": 55_000,
                "unemployed": 8_000,
                "retired": 28_000,
            })
        if self.dti_employment_adjustment is None:
            object.__setattr__(self, "dti_employment_adjustment", {
                "full_time": 0.0,
                "part_time": 0.05,
                "self_employed": 0.03,
                "unemployed": 0.15,
                "retired": -0.02,
            })


def _truncated_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    low: float,
    high: float,
    size: int,
) -> np.ndarray:
    """Sample from truncated normal distribution."""
    # Use inverse transform sampling for truncation
    from scipy import stats
    a, b = (low - mean) / std, (high - mean) / std
    return stats.truncnorm.rvs(a, b, loc=mean, scale=std, size=size, random_state=rng)


def _sample_employment_type(rng: np.random.Generator, config: GeneratorConfig) -> np.ndarray:
    """Sample employment type."""
    return rng.choice(config.employment_types, size=config.n_samples, p=config.employment_probs)


def _sample_age(rng: np.random.Generator, config: GeneratorConfig) -> np.ndarray:
    """Sample age from truncated normal."""
    return _truncated_normal(
        rng, config.age_mean, config.age_std,
        config.age_min, config.age_max, config.n_samples
    ).astype(int)


def _sample_income(rng: np.random.Generator, config: GeneratorConfig, employment: np.ndarray) -> np.ndarray:
    """Sample income conditional on employment type."""
    income = np.zeros(config.n_samples)
    for emp_type in config.employment_types:
        mask = employment == emp_type
        n = mask.sum()
        if n > 0:
            base = config.income_base[emp_type]
            # Log-normal to ensure positive and right-skewed
            log_mean = np.log(base) - 0.5 * np.log(1 + config.income_cv**2)
            log_std = np.sqrt(np.log(1 + config.income_cv**2))
            income[mask] = rng.lognormal(log_mean, log_std, n)
    return income


def _sample_work_tenure(rng: np.random.Generator, config: GeneratorConfig, age: np.ndarray, employment: np.ndarray) -> np.ndarray:
    """Sample work tenure capped by (age - 18), influenced by employment type."""
    max_tenure = (age - 18) * config.max_work_tenure_factor
    max_tenure = np.maximum(max_tenure, 0)

    # Base tenure: uniform up to max, but employment type shifts distribution
    tenure = np.zeros(config.n_samples)
    for emp_type in config.employment_types:
        mask = employment == emp_type
        n = mask.sum()
        if n == 0:
            continue
        # Stability factor by employment type
        stability = {
            "full_time": 0.7,
            "part_time": 0.4,
            "self_employed": 0.5,
            "unemployed": 0.05,
            "retired": 0.9,
        }[emp_type]
        # Sample from beta distribution scaled to max_tenure
        a, b = 2 * stability + 1, 2 * (1 - stability) + 1
        tenure[mask] = rng.beta(a, b, n) * max_tenure[mask]
    return tenure


def _sample_credit_tenure(rng: np.random.Generator, config: GeneratorConfig, age: np.ndarray, work_tenure: np.ndarray) -> np.ndarray:
    """Sample credit tenure correlated with work tenure, capped by (age - 18)."""
    max_tenure = np.maximum(age - 18, 0)
    # Correlated with work_tenure via Gaussian copula
    rho = config.credit_tenure_correlation
    z1 = (work_tenure / (max_tenure + 1e-6) - 0.5) * 2  # normalize to [-1, 1] approx
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(0, 1, config.n_samples)
    # Transform back to [0, 1] and scale
    credit_frac = 1 / (1 + np.exp(-z2))  # sigmoid
    return credit_frac * max_tenure


def _sample_requested_amount(rng: np.random.Generator, config: GeneratorConfig, income: np.ndarray) -> np.ndarray:
    """Sample requested amount as multiple of income."""
    ratio = rng.lognormal(
        np.log(config.amount_to_income_mean) - 0.5 * np.log(1 + config.amount_to_income_cv**2),
        np.sqrt(np.log(1 + config.amount_to_income_cv**2)),
        config.n_samples
    )
    return income * ratio


def _sample_debt_ratio(rng: np.random.Generator, config: GeneratorConfig, employment: np.ndarray) -> np.ndarray:
    """Sample debt-to-income ratio with employment adjustment."""
    base = rng.normal(config.dti_base_mean, config.dti_base_std, config.n_samples)
    adj = np.array([config.dti_employment_adjustment[e] for e in employment])
    dti = base + adj
    return np.clip(dti, 0.0, 1.5)  # cap at 150%


def _sample_payment_history(rng: np.random.Generator, config: GeneratorConfig, debt_ratio: np.ndarray) -> np.ndarray:
    """Sample payment history (delinquencies last 12 months). Correlated with debt ratio."""
    # Higher debt ratio -> more delinquencies
    lam = config.payment_history_lambda * (1 + 2 * debt_ratio)
    return rng.poisson(lam).clip(0, 5)


def _sample_prior_defaults(rng: np.random.Generator, config: GeneratorConfig, payment_history: np.ndarray) -> np.ndarray:
    """Sample prior defaults binary, correlated with payment history."""
    prob = config.prior_default_prob * (1 + 3 * (payment_history > 0).astype(float))
    return rng.binomial(1, prob)


def _sample_term(rng: np.random.Generator, config: GeneratorConfig) -> np.ndarray:
    """Sample loan term."""
    return rng.choice(config.term_options, size=config.n_samples, p=config.term_probs)


def _sample_interest_rate(rng: np.random.Generator, config: GeneratorConfig) -> np.ndarray:
    """Sample interest rate (for pricing, NOT used in latent risk)."""
    return rng.uniform(
        config.interest_rate_base - config.interest_rate_spread / 2,
        config.interest_rate_base + config.interest_rate_spread / 2,
        config.n_samples
    )


def _sample_employment_stability(employment: np.ndarray) -> np.ndarray:
    """Map employment type to stability score [0, 1]."""
    stability_map = {
        "full_time": 0.9,
        "part_time": 0.5,
        "self_employed": 0.6,
        "unemployed": 0.1,
        "retired": 0.95,
    }
    return np.array([stability_map[e] for e in employment])


def generate_synthetic_data(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """
    Generate synthetic credit risk dataset.

    Returns DataFrame with columns:
    - age, employment_type, income, work_tenure_years, credit_tenure_years
    - requested_amount, debt_to_income, payment_history, prior_defaults
    - term_months, interest_rate
    - default_label (target), default_probability (latent PD)
    """
    if config is None:
        config = GeneratorConfig()

    rng = np.random.default_rng(config.random_seed)

    # Ordered generation per S7: age → work_tenure/credit_tenure; employment → income; income → amount/dti
    age = _sample_age(rng, config)
    employment = _sample_employment_type(rng, config)
    income = _sample_income(rng, config, employment)
    work_tenure = _sample_work_tenure(rng, config, age, employment)
    credit_tenure = _sample_credit_tenure(rng, config, age, work_tenure)
    requested_amount = _sample_requested_amount(rng, config, income)
    debt_ratio = _sample_debt_ratio(rng, config, employment)
    payment_history = _sample_payment_history(rng, config, debt_ratio)
    prior_defaults = _sample_prior_defaults(rng, config, payment_history)
    term = _sample_term(rng, config)
    interest_rate = _sample_interest_rate(rng, config)
    employment_stability = _sample_employment_stability(employment)

    # Latent default probability (log-odds) per S7
    # interest_rate NOT included (avoids leakage)
    amount_to_income = requested_amount / (income + 1e-6)
    log_odds = (
        config.coef_intercept
        + config.coef_debt_ratio * debt_ratio
        + config.coef_amount_to_income * amount_to_income
        + config.coef_payment_history * payment_history
        + config.coef_prior_defaults * prior_defaults
        + config.coef_term_months * term
        + config.coef_employment_stability * employment_stability
        + config.coef_work_tenure * work_tenure
        + config.coef_credit_tenure * credit_tenure
        + config.coef_noise_scale * rng.normal(0, 1, config.n_samples)
    )

    default_prob = 1 / (1 + np.exp(-log_odds))
    default_label = rng.binomial(1, default_prob)

    # Calibrate intercept to hit target default rate (iterative, more precise)
    actual_rate = default_label.mean()
    if abs(actual_rate - config.target_default_rate) > 0.005:
        # Use the mean of log_odds to adjust intercept
        current_logodds_mean = np.mean(log_odds)
        target_logodds_mean = np.log(config.target_default_rate / (1 - config.target_default_rate))
        adjustment = target_logodds_mean - current_logodds_mean
        log_odds = log_odds + adjustment
        default_prob = 1 / (1 + np.exp(-log_odds))
        default_label = rng.binomial(1, default_prob)
        
        # One more pass if still off
        actual_rate = default_label.mean()
        if abs(actual_rate - config.target_default_rate) > 0.005:
            adjustment2 = np.log(config.target_default_rate / (1 - config.target_default_rate)) - np.log(actual_rate / (1 - actual_rate))
            log_odds = log_odds + adjustment2
            default_prob = 1 / (1 + np.exp(-log_odds))
            default_label = rng.binomial(1, default_prob)

    df = pd.DataFrame({
        "age": age,
        "employment_type": employment,
        "income": income.round(2),
        "work_tenure_years": work_tenure.round(2),
        "credit_tenure_years": credit_tenure.round(2),
        "requested_amount": requested_amount.round(2),
        "debt_to_income": debt_ratio.round(4),
        "payment_history": payment_history,
        "prior_defaults": prior_defaults,
        "term_months": term,
        "interest_rate": interest_rate.round(4),
        "default_label": default_label.astype(int),
        "default_probability": default_prob.round(6),
    })

    return df


def save_dataset(df: pd.DataFrame, path: str, format: Literal["parquet", "csv"] = "parquet") -> None:
    """Save dataset to parquet or csv."""
    if format == "parquet":
        df.to_parquet(path, index=False)
    elif format == "csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unknown format: {format}")


def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset from parquet or csv."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unknown format for path: {path}")


if __name__ == "__main__":
    # CLI for quick generation
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic credit risk data")
    parser.add_argument("-n", "--n-samples", type=int, default=200_000)
    parser.add_argument("--target-rate", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", type=str, default="data/synthetic_credit_risk.parquet")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    args = parser.parse_args()

    config = GeneratorConfig(n_samples=args.n_samples, target_default_rate=args.target_rate, random_seed=args.seed)
    df = generate_synthetic_data(config)
    save_dataset(df, args.output, args.format)
    print(f"Generated {len(df)} samples, default rate: {df.default_label.mean():.4f}")
    print(f"Saved to {args.output}")