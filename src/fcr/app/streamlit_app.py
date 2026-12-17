"""Streamlit tool for selecting a risk threshold and observing the portfolio (T6)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.fcr.app.service import (
    POLICY_NAMES,
    AppState,
    build_policy_comparison,
    load_app_state,
    segment_table,
    simulate_selected_policy,
)
from src.fcr.simulation.simulator import EconomicConfig

POLICY_OPTIONS = {
    "Umbral unico": "threshold",
    "Banda de revision manual": "review_band",
    "Aprobar todos": "approve_all",
}


def _fmt_money(value: float) -> str:
    return f"{value:,.0f}"


def _fmt_pct(value: float) -> str:
    return f"{value:.2%}"


@st.cache_resource(show_spinner="Cargando artefactos de T4/T5...")
def _load_state(base_dir: str) -> AppState:
    return load_app_state(base_dir)


def _policy_comparison_table(
    comparison: dict,
) -> pd.DataFrame:
    rows = []
    for name, result in comparison.items():
        s = result.summary
        rows.append(
            {
                "Politica": POLICY_NAMES.get(name, name),
                "Aprobacion": _fmt_pct(s["approval_rate"]),
                "Revision": _fmt_pct(s["review_rate"]),
                "Intereses": _fmt_money(s["total_interest"]),
                "Perdidas": _fmt_money(s["total_losses"]),
                "Originacion": _fmt_money(s["total_origination_cost"]),
                "Costo revision": _fmt_money(s["total_review_cost"]),
                "Ganancia": _fmt_money(s["total_profit"]),
            }
        )
    return pd.DataFrame(rows)


def _segment_display_table(result, segment_col: str) -> pd.DataFrame:
    df = segment_table(result, segment_col).copy()
    if df.empty:
        return df
    for col in ("Aprobacion", "Revision", "Participacion aprobados", "Default observado"):
        df[col] = df[col].map(_fmt_pct)
    df["PD media"] = df["PD media"].map(_fmt_pct)
    for col in ("Ganancia", "Perdidas"):
        df[col] = df[col].map(_fmt_money)
    return df


def main() -> None:
    st.set_page_config(
        page_title="Credit Risk — Simulador de politicas",
        layout="wide",
    )
    st.title("Credit Risk — Simulador de politicas de aprobacion")
    st.caption(
        "Datos sinteticos. Este scoring no es apto para tomar decisiones "
        "crediticias reales (S6)."
    )

    base_dir = Path(__file__).resolve().parents[3]
    try:
        state = _load_state(str(base_dir))
    except Exception as exc:  # pragma: no cover - shown in the UI
        st.error(
            "No se pudieron cargar los artefactos de T4/T5. "
            f"Ejecuta los runners de T4 y T5 primero. Detalle: {exc}"
        )
        st.stop()

    with st.sidebar:
        st.header("Politica crediticia")
        policy_label = st.radio(
            "Politica",
            options=list(POLICY_OPTIONS.keys()),
            index=0,
        )
        threshold = st.slider(
            "Threshold de riesgo (PD maxima aprobada)",
            min_value=0.0,
            max_value=1.0,
            value=float(state.t_star),
            step=0.005,
            format="%.3f",
            help="Aprobar si la PD estimada es menor o igual a este umbral.",
        )
        st.caption(
            f"Referencia calculada en calibracion: t* = {state.t_star:.3f} "
            "(barrido que maximiza la ganancia estimada)."
        )

        lower = st.slider(
            "Limite inferior de revision manual",
            min_value=0.0,
            max_value=1.0,
            value=float(state.review_lower),
            step=0.005,
            format="%.3f",
        )
        upper = st.slider(
            "Limite superior de revision manual",
            min_value=0.0,
            max_value=1.0,
            value=float(state.review_upper),
            step=0.005,
            format="%.3f",
        )
        st.caption(
            f"Banda inicial de S11: t* ± {state.review_half_width:.0%} = "
            f"[{state.review_lower:.3f}, {state.review_upper:.3f}]."
        )

        pricing_enabled = st.toggle(
            "Precio por riesgo (variante opcional)",
            value=False,
            help=(
                "Agrega una sobretasa anual por banda de PD. La PD se mantiene "
                "fija (sin retroalimentacion tasa -> PD). Arranca apagado."
            ),
        )
        st.divider()
        with st.expander("Supuestos economicos (S5)"):
            lgd_pct = st.slider(
                "LGD (%)",
                min_value=0,
                max_value=100,
                value=int(round(state.economy.lgd * 100)),
                step=1,
            )
            orig_pct = st.number_input(
                "Originacion (% del principal)",
                min_value=0.0,
                max_value=10.0,
                value=float(state.economy.origination_cost_rate * 100),
                step=0.1,
                format="%.2f",
            )
            review_pct = st.number_input(
                "Revision manual (% del principal)",
                min_value=0.0,
                max_value=10.0,
                value=float(state.economy.review_cost_rate * 100),
                step=0.1,
                format="%.2f",
            )
            sensitivity_pct = st.slider(
                "Sensibilidad de revision (%)",
                min_value=0,
                max_value=100,
                value=int(round(state.economy.review_sensitivity * 100)),
                step=1,
                help="Probabilidad de rechazar a un cliente que si incumple.",
            )
            specificity_pct = st.slider(
                "Especificidad de revision (%)",
                min_value=0,
                max_value=100,
                value=int(round(state.economy.review_specificity * 100)),
                step=1,
                help="Probabilidad de aprobar a un cliente que si paga.",
            )
            st.caption(
                "Bandas de precio por riesgo (ilustrativas, con PD fija): "
                + "; ".join(
                    f"PD <= {band.upper_pd:.0%}: +{band.annual_rate_addon:.0%}"
                    for band in state.economy.pricing_bands
                )
            )

    if lower > upper:
        st.error(
            "El limite inferior de revision debe ser menor o igual al limite superior."
        )
        st.stop()

    economy = EconomicConfig(
        lgd=lgd_pct / 100.0,
        origination_cost_rate=orig_pct / 100.0,
        review_cost_rate=review_pct / 100.0,
        review_sensitivity=sensitivity_pct / 100.0,
        review_specificity=specificity_pct / 100.0,
    )
    kind = POLICY_OPTIONS[policy_label]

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

    st.subheader("Cartera simulada (test)")
    info1, info2, info3, info4 = st.columns(4)
    info1.metric("Solicitudes en test", f"{summary['n_applicants']:,}")
    info2.metric(
        "Modelo oficial T4",
        f"{state.selected_model_name} ({state.selected_calibration})",
    )
    info3.metric("Threshold de referencia t*", f"{state.t_star:.3f}")
    info4.metric(
        "Banda inicial S11",
        f"[{state.review_lower:.2f}, {state.review_upper:.2f}]",
    )
    st.caption(
        "Politica activa: "
        f"{policy_label}"
        + (" + precio por riesgo" if pricing_enabled else "")
        + f". Aprobacion si PD <= {threshold:.3f}; banda de revision "
        f"[{lower:.3f}, {upper:.3f}]."
    )

    st.subheader("Resultado de la politica seleccionada")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ganancia estimada", _fmt_money(summary["total_profit"]))
    c2.metric("Tasa de aprobacion", _fmt_pct(summary["approval_rate"]))
    c3.metric("Tasa de revision", _fmt_pct(summary["review_rate"]))
    c4.metric("Tasa de rechazo", _fmt_pct(summary["rejected_rate"]))
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Intereses ganados", _fmt_money(summary["total_interest"]))
    c6.metric("Perdidas por default", _fmt_money(summary["total_losses"]))
    c7.metric("Costo de originacion", _fmt_money(summary["total_origination_cost"]))
    c8.metric("Costo de revision", _fmt_money(summary["total_review_cost"]))
    st.caption(
        f"Aprobados: {summary['n_approved']:,} de {summary['n_applicants']:,} | "
        f"Default observado en aprobados: "
        f"{_fmt_pct(summary['observed_default_rate_approved'])} | "
        f"PD media en aprobados: {_fmt_pct(summary['mean_pd_approved'])} | "
        f"Perdida esperada en aprobados: "
        f"{_fmt_money(summary['expected_loss_approved'])}"
    )

    st.subheader("Comparacion de politicas con los controles actuales")
    comparison = build_policy_comparison(
        state,
        threshold=threshold,
        lower_threshold=lower,
        upper_threshold=upper,
        economy=economy,
    )
    st.dataframe(
        _policy_comparison_table(comparison),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Distribucion por segmento (politica activa)")
    tabs = st.tabs(["Empleo", "Banda de ingreso", "Banda etaria"])
    for tab, segment_col in zip(
        tabs, ["employment_type", "income_band", "age_band"]
    ):
        with tab:
            st.dataframe(
                _segment_display_table(result, segment_col),
                hide_index=True,
                use_container_width=True,
            )

    with st.expander("Barrido de umbral en calibracion (referencia)"):
        sweep = state.t5_report.get("calibration_sweep", {})
        if sweep:
            sweep_df = pd.DataFrame(
                {
                    "Threshold": sweep.get("thresholds", []),
                    "Ganancia en calibracion": sweep.get("profits", []),
                    "Tasa de aprobacion": sweep.get("approval_rates", []),
                }
            )
            if not sweep_df.empty:
                st.line_chart(
                    sweep_df.set_index("Threshold")[["Ganancia en calibracion"]]
                )
            st.caption(
                f"t* de calibracion = {state.t_star:.3f}. "
                "El test solo evalua politicas definidas; el barrido no usa test."
            )

    st.subheader("Limitaciones y alcance")
    for note in state.t5_report.get("limitations", []):
        st.write(f"- {note}")


if __name__ == "__main__":
    main()
