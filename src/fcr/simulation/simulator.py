"""Parametrized credit policy simulator per S5 and S10.

Simplified v1 economics (S5):
- If the client pays: interest income = principal * annual_rate * term_months / 12.
- If the client defaults: loss = principal * LGD (recovery is 1 - LGD).
- Every approved loan pays an origination cost = principal * origination_cost_rate.
- Every reviewed applicant pays a review cost = principal * review_cost_rate.
- Manual review uses configurable sensitivity/specificity with a seeded RNG.
- Risk-based pricing adds an annual rate add-on by PD band; PD stays fixed.
- No monthly amortization, discounting, prepayment, partial payments, or funding cost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.fcr.data.generator import load_dataset
from src.fcr.modeling.train import assign_segments


@dataclass(frozen=True)
class PricingBand:
    """Risk-based pricing band: add annual rate points for PD up to upper_pd."""

    upper_pd: float
    annual_rate_addon: float

    def __post_init__(self) -> None:
        if not (0.0 < self.upper_pd <= 1.0):
            raise ValueError("upper_pd must be in (0, 1]")
        if self.annual_rate_addon < 0.0:
            raise ValueError("annual_rate_addon must be non-negative")


DEFAULT_PRICING_BANDS: tuple[PricingBand, ...] = (
    PricingBand(0.05, 0.00),
    PricingBand(0.10, 0.02),
    PricingBand(0.15, 0.04),
    PricingBand(0.20, 0.07),
    PricingBand(0.30, 0.10),
    PricingBand(1.00, 0.15),
)


@dataclass(frozen=True)
class EconomicConfig:
    """Economy parameters in one place (S5). Defaults are illustrative."""

    lgd: float = 0.70
    origination_cost_rate: float = 0.01
    review_cost_rate: float = 0.005
    review_sensitivity: float = 0.70
    review_specificity: float = 0.70
    months_per_year: float = 12.0
    pricing_bands: tuple[PricingBand, ...] = DEFAULT_PRICING_BANDS

    def __post_init__(self) -> None:
        for name in (
            "lgd",
            "review_sensitivity",
            "review_specificity",
        ):
            value = getattr(self, name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("origination_cost_rate", "review_cost_rate"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.months_per_year <= 0.0:
            raise ValueError("months_per_year must be positive")
        if not self.pricing_bands:
            raise ValueError("pricing_bands must not be empty")
        previous = 0.0
        for band in self.pricing_bands:
            if band.upper_pd <= previous:
                raise ValueError("pricing_bands must be strictly increasing by upper_pd")
            previous = band.upper_pd
        if self.pricing_bands[-1].upper_pd < 1.0:
            raise ValueError("the last pricing band must cover PD up to 1.0")

    @property
    def recovery_rate(self) -> float:
        return 1.0 - self.lgd


@dataclass(frozen=True)
class SweepConfig:
    """Threshold sweep grid on calibration (S10)."""

    threshold_min: float = 0.0
    threshold_max: float = 1.0
    n_steps: int = 201

    def __post_init__(self) -> None:
        if self.n_steps < 2:
            raise ValueError("n_steps must be at least 2")
        if not (0.0 <= self.threshold_min <= self.threshold_max <= 1.0):
            raise ValueError("threshold grid must be inside [0, 1]")

    def threshold_grid(self) -> np.ndarray:
        return np.linspace(self.threshold_min, self.threshold_max, self.n_steps)


@dataclass(frozen=True)
class PolicyDefaults:
    """Initial tool defaults from S11 (used later by the Streamlit tool)."""

    review_band_half_width: float = 0.05
    pricing_enabled: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.review_band_half_width <= 0.5):
            raise ValueError("review_band_half_width must be in [0, 0.5]")


@dataclass(frozen=True)
class PolicySpec:
    """Credit policy definition."""

    kind: Literal["approve_all", "threshold", "review_band"] = "threshold"
    threshold: float = 0.15
    lower_threshold: float = 0.10
    upper_threshold: float = 0.20
    pricing_enabled: bool = False
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.kind not in ("approve_all", "threshold", "review_band"):
            raise ValueError(f"Unknown policy kind: {self.kind}")
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold must be in [0, 1]")
        if not (0.0 <= self.lower_threshold <= self.upper_threshold <= 1.0):
            raise ValueError("review band requires 0 <= lower_threshold <= upper_threshold <= 1")


@dataclass
class PolicyResult:
    """Result of simulating one policy over a portfolio."""

    policy: PolicySpec
    economy: EconomicConfig
    summary: dict[str, Any]
    segment_distribution: dict[str, dict[str, dict[str, float]]]
    approved_mask: np.ndarray
    reviewed_mask: np.ndarray
    rejected_mask: np.ndarray
    profit_per_applicant: np.ndarray
    interest_per_applicant: np.ndarray
    loss_per_applicant: np.ndarray
    origination_cost_per_applicant: np.ndarray
    review_cost_per_applicant: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": asdict(self.policy),
            "economy": asdict(self.economy),
            "summary": self.summary,
            "segment_distribution": self.segment_distribution,
        }


@dataclass
class ThresholdSweepResult:
    """Threshold sweep result computed on calibration only."""

    thresholds: np.ndarray
    profits: np.ndarray
    approval_rates: np.ndarray
    best_threshold: float
    best_profit: float
    best_result: PolicyResult
    sweep_config: SweepConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "sweep_config": asdict(self.sweep_config),
            "thresholds": self.thresholds.tolist(),
            "profits": self.profits.tolist(),
            "approval_rates": self.approval_rates.tolist(),
            "best_threshold": self.best_threshold,
            "best_profit": self.best_profit,
            "best_summary": self.best_result.summary,
        }


REQUIRED_PORTFOLIO_COLUMNS = (
    "requested_amount",
    "term_months",
    "interest_rate",
    "default_label",
    "pd",
)
SEGMENT_COLUMNS = ("employment_type", "income_band", "age_band")


def _validate_portfolio(portfolio: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_PORTFOLIO_COLUMNS if col not in portfolio.columns]
    if missing:
        raise ValueError(f"Portfolio is missing columns: {missing}")
    if len(portfolio) == 0:
        raise ValueError("Portfolio must not be empty")


def _pricing_addons(pd_values: np.ndarray, economy: EconomicConfig) -> np.ndarray:
    addons = np.zeros(len(pd_values), dtype=float)
    assigned = np.zeros(len(pd_values), dtype=bool)
    for band in economy.pricing_bands:
        mask = (~assigned) & (pd_values <= band.upper_pd)
        addons[mask] = band.annual_rate_addon
        assigned |= mask
    return addons


def _economic_core(
    portfolio: pd.DataFrame,
    approved: np.ndarray,
    reviewed: np.ndarray,
    auto_approved: np.ndarray,
    economy: EconomicConfig,
    pricing_enabled: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    principal = portfolio["requested_amount"].to_numpy(dtype=float)
    term_years = portfolio["term_months"].to_numpy(dtype=float) / economy.months_per_year
    base_rate = portfolio["interest_rate"].to_numpy(dtype=float)
    pd_values = portfolio["pd"].to_numpy(dtype=float)
    defaults = portfolio["default_label"].to_numpy(dtype=int) == 1

    if pricing_enabled:
        effective_rate = base_rate + _pricing_addons(pd_values, economy)
    else:
        effective_rate = base_rate

    pays = ~defaults
    interest = np.where(approved & pays, principal * effective_rate * term_years, 0.0)
    losses = np.where(approved & defaults, principal * economy.lgd, 0.0)
    origination_cost = np.where(approved, principal * economy.origination_cost_rate, 0.0)
    review_cost = np.where(reviewed, principal * economy.review_cost_rate, 0.0)
    profit = interest - losses - origination_cost - review_cost
    rejected = ~approved

    n = len(portfolio)
    n_approved = int(approved.sum())
    n_reviewed = int(reviewed.sum())
    n_auto_approved = int(auto_approved.sum())
    n_approved_via_review = int((approved & reviewed).sum())
    n_defaults_approved = int((approved & defaults).sum())
    expected_loss_approved = float(
        np.sum(np.where(approved, pd_values * principal * economy.lgd, 0.0))
    )
    summary: dict[str, Any] = {
        "n_applicants": int(n),
        "n_approved": n_approved,
        "n_reviewed": n_reviewed,
        "n_rejected": int(rejected.sum()),
        "n_auto_approved": n_auto_approved,
        "n_approved_via_review": n_approved_via_review,
        "approval_rate": float(n_approved / n),
        "rejected_rate": float(rejected.sum() / n),
        "review_rate": float(n_reviewed / n),
        "auto_approve_rate": float(n_auto_approved / n),
        "approved_via_review_rate": float(n_approved_via_review / n),
        "total_interest": float(interest.sum()),
        "total_losses": float(losses.sum()),
        "total_origination_cost": float(origination_cost.sum()),
        "total_review_cost": float(review_cost.sum()),
        "total_profit": float(profit.sum()),
        "profit_per_applicant": float(profit.sum() / n),
        "expected_loss_approved": expected_loss_approved,
        "observed_default_rate_approved": (
            float(n_defaults_approved / n_approved) if n_approved else 0.0
        ),
        "mean_pd_approved": (
            float(np.mean(pd_values[approved])) if n_approved else 0.0
        ),
    }
    arrays = {
        "profit": profit,
        "interest": interest,
        "losses": losses,
        "origination_cost": origination_cost,
        "review_cost": review_cost,
        "approved": approved,
        "reviewed": reviewed,
        "rejected": rejected,
        "auto_approved": auto_approved,
    }
    return summary, arrays


def _segment_distribution(
    portfolio: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    economy: EconomicConfig,
) -> dict[str, dict[str, dict[str, float]]]:
    approved = arrays["approved"]
    reviewed = arrays["reviewed"]
    rejected = arrays["rejected"]
    profit = arrays["profit"]
    interest = arrays["interest"]
    losses = arrays["losses"]
    origination_cost = arrays["origination_cost"]
    review_cost = arrays["review_cost"]
    auto_approved = arrays["auto_approved"]
    pd_values = portfolio["pd"].to_numpy(dtype=float)
    defaults = portfolio["default_label"].to_numpy(dtype=int) == 1

    n = len(portfolio)
    total_approved = max(int(approved.sum()), 1)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for col in SEGMENT_COLUMNS:
        if col not in portfolio.columns:
            continue
        col_out: dict[str, dict[str, float]] = {}
        for val, idx in portfolio.groupby(col, observed=True).indices.items():
            idx = np.asarray(idx)
            if len(idx) == 0:
                continue
            ap = approved[idx]
            rv = reviewed[idx]
            rj = rejected[idx]
            auto = auto_approved[idx]
            col_out[str(val)] = {
                "count": int(len(idx)),
                "share_of_portfolio": float(len(idx) / n),
                "approved_count": int(ap.sum()),
                "share_of_approved": float(ap.sum() / total_approved),
                "approval_rate": float(ap.mean()),
                "rejected_rate": float(rj.mean()),
                "review_rate": float(rv.mean()),
                "auto_approve_rate": float(auto.mean()),
                "profit": float(profit[idx].sum()),
                "interest": float(interest[idx].sum()),
                "losses": float(losses[idx].sum()),
                "origination_cost": float(origination_cost[idx].sum()),
                "review_cost": float(review_cost[idx].sum()),
                "mean_pd": float(pd_values[idx].mean()),
                "observed_default_rate": float(defaults[idx].mean()),
            }
        out[col] = col_out
    return out


def simulate_policy(
    portfolio: pd.DataFrame,
    policy: PolicySpec | None = None,
    economy: EconomicConfig | None = None,
    *,
    include_segments: bool = True,
) -> PolicyResult:
    """Simulate one credit policy over a portfolio with known default labels."""
    if policy is None:
        policy = PolicySpec()
    if economy is None:
        economy = EconomicConfig()
    _validate_portfolio(portfolio)

    pd_values = portfolio["pd"].to_numpy(dtype=float)
    defaults = portfolio["default_label"].to_numpy(dtype=int) == 1
    n = len(portfolio)
    ones = np.ones(n, dtype=bool)
    zeros = np.zeros(n, dtype=bool)

    if policy.kind == "approve_all":
        auto_approved = ones.copy()
        reviewed = zeros.copy()
        approved = ones.copy()
    elif policy.kind == "threshold":
        auto_approved = pd_values <= policy.threshold
        reviewed = zeros.copy()
        approved = auto_approved.copy()
    else:  # review_band
        lower = policy.lower_threshold
        upper = policy.upper_threshold
        auto_approved = pd_values < lower
        reviewed = (pd_values >= lower) & (pd_values <= upper)
        approved = auto_approved.copy()
        if reviewed.any():
            rng = np.random.default_rng(policy.random_state)
            draws = rng.random(n)
            true_defaulters = reviewed & defaults
            good_applicants = reviewed & ~defaults
            # Sensitivity: probability of rejecting a true defaulter in review.
            approved[true_defaulters] = (
                draws[true_defaulters] >= economy.review_sensitivity
            )
            # Specificity: probability of approving a good applicant in review.
            approved[good_applicants] = (
                draws[good_applicants] < economy.review_specificity
            )

    summary, arrays = _economic_core(
        portfolio,
        approved,
        reviewed,
        auto_approved,
        economy,
        policy.pricing_enabled,
    )
    segment_distribution = (
        _segment_distribution(portfolio, arrays, economy)
        if include_segments
        else {}
    )
    return PolicyResult(
        policy=policy,
        economy=economy,
        summary=summary,
        segment_distribution=segment_distribution,
        approved_mask=arrays["approved"],
        reviewed_mask=arrays["reviewed"],
        rejected_mask=arrays["rejected"],
        profit_per_applicant=arrays["profit"],
        interest_per_applicant=arrays["interest"],
        loss_per_applicant=arrays["losses"],
        origination_cost_per_applicant=arrays["origination_cost"],
        review_cost_per_applicant=arrays["review_cost"],
    )


def select_optimal_threshold(
    portfolio: pd.DataFrame,
    economy: EconomicConfig | None = None,
    sweep_config: SweepConfig | None = None,
    pricing_enabled: bool = False,
    random_state: int = 42,
) -> ThresholdSweepResult:
    """Sweep single-threshold policies and return the profit-maximizing threshold."""
    if economy is None:
        economy = EconomicConfig()
    if sweep_config is None:
        sweep_config = SweepConfig()
    _validate_portfolio(portfolio)

    thresholds = sweep_config.threshold_grid()
    profits = np.empty(len(thresholds), dtype=float)
    approval_rates = np.empty(len(thresholds), dtype=float)

    best_index = 0
    best_profit = -float("inf")
    for i, threshold in enumerate(thresholds):
        spec = PolicySpec(
            kind="threshold",
            threshold=float(threshold),
            pricing_enabled=pricing_enabled,
            random_state=random_state,
        )
        result = simulate_policy(
            portfolio, spec, economy, include_segments=False
        )
        profit = float(result.summary["total_profit"])
        profits[i] = profit
        approval_rates[i] = float(result.summary["approval_rate"])
        if profit > best_profit:
            best_profit = profit
            best_index = i

    best_threshold = float(thresholds[best_index])
    best_result = simulate_policy(
        portfolio,
        PolicySpec(
            kind="threshold",
            threshold=best_threshold,
            pricing_enabled=pricing_enabled,
            random_state=random_state,
        ),
        economy,
    )
    return ThresholdSweepResult(
        thresholds=thresholds,
        profits=profits,
        approval_rates=approval_rates,
        best_threshold=best_threshold,
        best_profit=best_profit,
        best_result=best_result,
        sweep_config=sweep_config,
    )


def load_policy_portfolios(
    dataset_path: str,
    predictions_path: str,
    segment_bins: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Join T4 predictions with applicant data and build calibration/test portfolios."""
    df = load_dataset(dataset_path)
    predictions = pd.read_parquet(predictions_path)
    base = df.reset_index().rename(columns={"index": "row_index"})
    merged = predictions.merge(
        base, on="row_index", how="left", validate="many_to_one"
    )
    if merged["default_label"].isna().any():
        raise ValueError("Predictions contain row_index values missing from the dataset")
    if not (
        merged["y_true"].astype(int) == merged["default_label"].astype(int)
    ).all():
        raise ValueError("Prediction y_true does not match dataset default_label")
    merged = merged.drop(columns=["y_true"])

    income_edges = np.asarray(segment_bins["income_edges"], dtype=float)
    income_labels = list(segment_bins["income_labels"])
    age_bins = tuple(segment_bins["age_bins"])
    age_labels = tuple(segment_bins["age_labels"])
    segments = assign_segments(
        merged,
        income_edges,
        income_labels,
        age_bins,
        age_labels,
    )
    for col in segments.columns:
        merged[col] = segments[col]

    out: dict[str, pd.DataFrame] = {}
    for split in ("calib", "test"):
        part = merged[merged["split"] == split].copy()
        if part.empty:
            raise ValueError(f"No rows found for split: {split}")
        out[split] = part.reset_index(drop=True)
    return out
