"""Data/state and simulation helpers behind the Streamlit tool (T6/S11)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.fcr.simulation.simulator import (
    EconomicConfig,
    PolicyResult,
    PolicySpec,
    load_policy_portfolios,
    simulate_policy,
)

POLICY_NAMES = {
    "approve_all": "Aprobar todos",
    "threshold": "Umbral unico",
    "review_band": "Banda de revision manual",
    "risk_pricing": "Umbral + precio por riesgo",
}

SEGMENT_LABELS = {
    "employment_type": "Empleo",
    "income_band": "Banda de ingreso",
    "age_band": "Banda etaria",
}


@dataclass(frozen=True)
class AppState:
    """Loaded artifacts and defaults used by the official simulator."""

    calib: pd.DataFrame
    test: pd.DataFrame
    t4_report: dict[str, Any]
    t5_report: dict[str, Any]
    t_star: float
    review_lower: float
    review_upper: float
    review_half_width: float
    economy: EconomicConfig

    @property
    def selected_model_name(self) -> str:
        return str(self.t4_report.get("selected_model", ""))

    @property
    def selected_calibration(self) -> str:
        return str(self.t4_report.get("selected_calibration", ""))


def load_app_state(base_dir: str | Path = ".") -> AppState:
    """Load T4/T5 artifacts and build the official test portfolio (S11)."""
    base = Path(base_dir)
    t4_path = base / "reports" / "t4" / "model_report.json"
    t5_path = base / "reports" / "t5" / "policy_report.json"
    data_path = base / "data" / "synthetic_credit_risk.parquet"
    preds_path = base / "data" / "processed" / "t4_predictions.parquet"
    for path in (t4_path, t5_path, data_path, preds_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing artifact: {path}. Run T4 and T5 runners first."
            )

    with open(t4_path, "r", encoding="utf-8") as fh:
        t4_report = json.load(fh)
    with open(t5_path, "r", encoding="utf-8") as fh:
        t5_report = json.load(fh)

    portfolios = load_policy_portfolios(
        str(data_path), str(preds_path), t4_report["segment_bins"]
    )
    initial = t5_report["initial_threshold"]
    t_star = float(initial["t_star"])
    review_lower = float(initial["review_lower"])
    review_upper = float(initial["review_upper"])
    review_half_width = float(
        initial.get("review_half_width", 0.05)
    )
    economy = EconomicConfig()
    return AppState(
        calib=portfolios["calib"],
        test=portfolios["test"],
        t4_report=t4_report,
        t5_report=t5_report,
        t_star=t_star,
        review_lower=review_lower,
        review_upper=review_upper,
        review_half_width=review_half_width,
        economy=economy,
    )


def simulate_selected_policy(
    state: AppState,
    kind: str,
    threshold: float,
    lower_threshold: float,
    upper_threshold: float,
    pricing_enabled: bool,
    economy: EconomicConfig | None = None,
) -> PolicyResult:
    """Simulate the policy selected in the UI on the official test portfolio."""
    if kind not in ("approve_all", "threshold", "review_band"):
        raise ValueError(f"Unknown policy kind: {kind}")
    if lower_threshold > upper_threshold:
        raise ValueError("lower_threshold must be <= upper_threshold")
    spec = PolicySpec(
        kind=kind,  # type: ignore[arg-type]
        threshold=float(threshold),
        lower_threshold=float(lower_threshold),
        upper_threshold=float(upper_threshold),
        pricing_enabled=bool(pricing_enabled),
        random_state=42,
    )
    return simulate_policy(state.test, spec, economy or state.economy)


def build_policy_comparison(
    state: AppState,
    threshold: float,
    lower_threshold: float,
    upper_threshold: float,
    economy: EconomicConfig | None = None,
) -> dict[str, PolicyResult]:
    """Simulate the S10 policy set on test with the current control values."""
    econ = economy or state.economy
    specs = {
        "approve_all": PolicySpec(kind="approve_all", pricing_enabled=False),
        "threshold": PolicySpec(
            kind="threshold", threshold=float(threshold), pricing_enabled=False
        ),
        "review_band": PolicySpec(
            kind="review_band",
            lower_threshold=float(lower_threshold),
            upper_threshold=float(upper_threshold),
            pricing_enabled=False,
        ),
        "risk_pricing": PolicySpec(
            kind="threshold", threshold=float(threshold), pricing_enabled=True
        ),
    }
    return {
        name: simulate_policy(state.test, spec, econ)
        for name, spec in specs.items()
    }


def segment_rows(
    result: PolicyResult,
    segment_col: str,
) -> list[dict[str, Any]]:
    """Flatten one segment distribution for display in a table."""
    rows: list[dict[str, Any]] = []
    for label, entry in result.segment_distribution.get(segment_col, {}).items():
        rows.append(
            {
                "Segmento": label,
                "N": entry["count"],
                "Aprobacion": entry["approval_rate"],
                "Revision": entry["review_rate"],
                "Participacion aprobados": entry["share_of_approved"],
                "Ganancia": entry["profit"],
                "Perdidas": entry["losses"],
                "PD media": entry["mean_pd"],
                "Default observado": entry["observed_default_rate"],
            }
        )
    return rows


def segment_table(result: PolicyResult, segment_col: str) -> pd.DataFrame:
    """Return a segment distribution as a DataFrame."""
    return pd.DataFrame(segment_rows(result, segment_col))
