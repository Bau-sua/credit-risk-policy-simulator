"""Streamlit tool for selecting a risk threshold and observing the portfolio (T6).

English is the default language. A language selector switches the whole UI to
Spanish.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.fcr.app.i18n import LIMITATIONS, t
from src.fcr.app.service import (
    AppState,
    build_policy_comparison,
    load_app_state,
    segment_table,
    simulate_selected_policy,
)
from src.fcr.simulation.simulator import EconomicConfig

LANGUAGE_OPTIONS = ("English", "Español")
POLICY_KINDS = ("threshold", "review_band", "approve_all")
POLICY_TEXT_KEYS = {
    "threshold": "policy_threshold",
    "review_band": "policy_review",
    "approve_all": "policy_approve_all",
    "risk_pricing": "policy_risk_pricing",
}
SEGMENT_TABS = (
    ("employment_type", "tab_employment"),
    ("income_band", "tab_income"),
    ("age_band", "tab_age"),
)


def _fmt_money(value: float) -> str:
    return f"{value:,.0f}"


def _fmt_pct(value: float) -> str:
    return f"{value:.2%}"


@st.cache_resource(show_spinner="Loading T4/T5 artifacts...")
def _load_state(base_dir: str) -> AppState:
    return load_app_state(base_dir)


def _policy_names(lang: str) -> dict[str, str]:
    return {kind: t(lang, key) for kind, key in POLICY_TEXT_KEYS.items()}


def _policy_comparison_table(
    comparison: dict,
    lang: str,
) -> pd.DataFrame:
    names = _policy_names(lang)
    rows = []
    for name, result in comparison.items():
        s = result.summary
        rows.append(
            {
                t(lang, "col_policy"): names.get(name, name),
                t(lang, "col_approval"): _fmt_pct(s["approval_rate"]),
                t(lang, "col_review"): _fmt_pct(s["review_rate"]),
                t(lang, "col_interest"): _fmt_money(s["total_interest"]),
                t(lang, "col_losses"): _fmt_money(s["total_losses"]),
                t(lang, "col_origination"): _fmt_money(s["total_origination_cost"]),
                t(lang, "col_review_cost"): _fmt_money(s["total_review_cost"]),
                t(lang, "col_profit"): _fmt_money(s["total_profit"]),
            }
        )
    return pd.DataFrame(rows)


def _segment_display_table(
    result,
    segment_col: str,
    lang: str,
) -> pd.DataFrame:
    df = segment_table(result, segment_col).copy()
    if df.empty:
        return df
    for col in (
        "approval_rate",
        "review_rate",
        "share_of_approved",
        "mean_pd",
        "observed_default_rate",
    ):
        df[col] = df[col].map(_fmt_pct)
    for col in ("profit", "losses"):
        df[col] = df[col].map(_fmt_money)
    return df.rename(
        columns={
            "segment": t(lang, "seg_segment"),
            "count": t(lang, "seg_count"),
            "approval_rate": t(lang, "seg_approval"),
            "review_rate": t(lang, "seg_review"),
            "share_of_approved": t(lang, "seg_share"),
            "profit": t(lang, "seg_profit"),
            "losses": t(lang, "seg_losses"),
            "mean_pd": t(lang, "seg_mean_pd"),
            "observed_default_rate": t(lang, "seg_default"),
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="Credit Risk — Policy Simulator",
        layout="wide",
    )

    with st.sidebar:
        language_choice = st.radio(
            "Language / Idioma",
            options=list(LANGUAGE_OPTIONS),
            index=0,
            horizontal=True,
        )
    lang = "en" if language_choice == LANGUAGE_OPTIONS[0] else "es"
    policy_names = _policy_names(lang)

    st.title(t(lang, "title"))
    st.caption(t(lang, "caption"))

    base_dir = Path(__file__).resolve().parents[3]
    try:
        state = _load_state(str(base_dir))
    except Exception as exc:  # pragma: no cover - shown in the UI
        st.error(t(lang, "error_load").format(exc=exc))
        st.stop()

    with st.sidebar:
        st.header(t(lang, "sidebar_header"))
        policy_options = [policy_names[kind] for kind in POLICY_KINDS]
        policy_label = st.radio(
            t(lang, "policy_label"),
            options=policy_options,
            index=0,
        )
        kind = POLICY_KINDS[policy_options.index(policy_label)]

        threshold = st.slider(
            t(lang, "threshold_slider"),
            min_value=0.0,
            max_value=1.0,
            value=float(state.t_star),
            step=0.005,
            format="%.3f",
            help=t(lang, "threshold_help"),
        )
        st.caption(t(lang, "threshold_ref").format(t_star=state.t_star))

        lower = st.slider(
            t(lang, "lower_slider"),
            min_value=0.0,
            max_value=1.0,
            value=float(state.review_lower),
            step=0.005,
            format="%.3f",
        )
        upper = st.slider(
            t(lang, "upper_slider"),
            min_value=0.0,
            max_value=1.0,
            value=float(state.review_upper),
            step=0.005,
            format="%.3f",
        )
        st.caption(
            t(lang, "band_ref").format(
                half=state.review_half_width,
                lower=state.review_lower,
                upper=state.review_upper,
            )
        )

        pricing_enabled = st.toggle(
            t(lang, "pricing_toggle"),
            value=False,
            help=t(lang, "pricing_help"),
        )
        st.divider()
        with st.expander(t(lang, "econ_expander")):
            lgd_pct = st.slider(
                t(lang, "lgd_label"),
                min_value=0,
                max_value=100,
                value=int(round(state.economy.lgd * 100)),
                step=1,
            )
            orig_pct = st.number_input(
                t(lang, "origin_label"),
                min_value=0.0,
                max_value=10.0,
                value=float(state.economy.origination_cost_rate * 100),
                step=0.1,
                format="%.2f",
            )
            review_pct = st.number_input(
                t(lang, "review_cost_label"),
                min_value=0.0,
                max_value=10.0,
                value=float(state.economy.review_cost_rate * 100),
                step=0.1,
                format="%.2f",
            )
            sensitivity_pct = st.slider(
                t(lang, "sensitivity_label"),
                min_value=0,
                max_value=100,
                value=int(round(state.economy.review_sensitivity * 100)),
                step=1,
                help=t(lang, "sensitivity_help"),
            )
            specificity_pct = st.slider(
                t(lang, "specificity_label"),
                min_value=0,
                max_value=100,
                value=int(round(state.economy.review_specificity * 100)),
                step=1,
                help=t(lang, "specificity_help"),
            )
            bands = "; ".join(
                f"PD <= {band.upper_pd:.0%}: +{band.annual_rate_addon:.0%}"
                for band in state.economy.pricing_bands
            )
            st.caption(t(lang, "pricing_bands_caption").format(bands=bands))

    if lower > upper:
        st.error(t(lang, "band_error"))
        st.stop()

    economy = EconomicConfig(
        lgd=lgd_pct / 100.0,
        origination_cost_rate=orig_pct / 100.0,
        review_cost_rate=review_pct / 100.0,
        review_sensitivity=sensitivity_pct / 100.0,
        review_specificity=specificity_pct / 100.0,
    )

    result = simulate_selected_policy(
        state,
        kind=kind,
        threshold=threshold,
        lower_threshold=lower,
        upper_threshold=upper,
        pricing_enabled=pricing_enabled,
        economy=economy,
    )
    summary = result.summary

    st.subheader(t(lang, "portfolio_header"))
    info1, info2, info3, info4 = st.columns(4)
    info1.metric(t(lang, "metric_test_applicants"), f"{summary['n_applicants']:,}")
    info2.metric(
        t(lang, "metric_official_model"),
        f"{state.selected_model_name} ({state.selected_calibration})",
    )
    info3.metric(t(lang, "metric_t_star"), f"{state.t_star:.3f}")
    info4.metric(
        t(lang, "metric_initial_band"),
        f"[{state.review_lower:.2f}, {state.review_upper:.2f}]",
    )
    pricing_suffix = t(lang, "pricing_suffix") if pricing_enabled else ""
    st.caption(
        t(lang, "active_policy").format(
            policy=policy_label,
            pricing=pricing_suffix,
            threshold=threshold,
            lower=lower,
            upper=upper,
        )
    )

    st.subheader(t(lang, "result_header"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t(lang, "metric_profit"), _fmt_money(summary["total_profit"]))
    c2.metric(t(lang, "metric_approval"), _fmt_pct(summary["approval_rate"]))
    c3.metric(t(lang, "metric_review_rate"), _fmt_pct(summary["review_rate"]))
    c4.metric(t(lang, "metric_reject_rate"), _fmt_pct(summary["rejected_rate"]))
    c5, c6, c7, c8 = st.columns(4)
    c5.metric(t(lang, "metric_interest"), _fmt_money(summary["total_interest"]))
    c6.metric(t(lang, "metric_losses"), _fmt_money(summary["total_losses"]))
    c7.metric(
        t(lang, "metric_origination"),
        _fmt_money(summary["total_origination_cost"]),
    )
    c8.metric(t(lang, "metric_review_cost"), _fmt_money(summary["total_review_cost"]))
    st.caption(
        t(lang, "summary_caption").format(
            n_approved=summary["n_approved"],
            n_total=summary["n_applicants"],
            default_rate=_fmt_pct(summary["observed_default_rate_approved"]),
            mean_pd=_fmt_pct(summary["mean_pd_approved"]),
            expected_loss=_fmt_money(summary["expected_loss_approved"]),
        )
    )

    st.subheader(t(lang, "comparison_header"))
    comparison = build_policy_comparison(
        state,
        threshold=threshold,
        lower_threshold=lower,
        upper_threshold=upper,
        economy=economy,
    )
    st.dataframe(
        _policy_comparison_table(comparison, lang),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader(t(lang, "segment_header"))
    tabs = st.tabs([t(lang, key) for _, key in SEGMENT_TABS])
    for tab, (segment_col, _) in zip(tabs, SEGMENT_TABS):
        with tab:
            st.dataframe(
                _segment_display_table(result, segment_col, lang),
                hide_index=True,
                use_container_width=True,
            )

    with st.expander(t(lang, "sweep_expander")):
        sweep = state.t5_report.get("calibration_sweep", {})
        if sweep:
            sweep_df = pd.DataFrame(
                {
                    t(lang, "sweep_chart_threshold"): sweep.get("thresholds", []),
                    t(lang, "sweep_chart_profit"): sweep.get("profits", []),
                }
            )
            if not sweep_df.empty:
                st.line_chart(
                    sweep_df.set_index(t(lang, "sweep_chart_threshold"))[
                        [t(lang, "sweep_chart_profit")]
                    ]
                )
            st.caption(t(lang, "sweep_caption").format(t_star=state.t_star))

    st.subheader(t(lang, "limitations_header"))
    for note in LIMITATIONS[lang]:
        st.write(f"- {note}")


if __name__ == "__main__":
    main()
