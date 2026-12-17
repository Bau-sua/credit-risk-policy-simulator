"""Reproducible T5 runner: calibration sweep and test evaluation of defined policies."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.fcr.simulation.simulator import (
    EconomicConfig,
    PolicyDefaults,
    PolicySpec,
    SweepConfig,
    load_policy_portfolios,
    select_optimal_threshold,
    simulate_policy,
)


POLICY_LABELS = {
    "approve_all": "Aprobar todos (baseline)",
    "threshold_t_star": "Umbral unico t*",
    "review_band": "Banda de revision manual",
    "risk_pricing_variant": "Umbral t* + precio por riesgo",
}


def _fmt_money(value: float) -> str:
    return f"{value:,.2f}"


def _write_markdown_report(path: Path, report: dict) -> None:
    lines: list[str] = []
    lines.append("# T5 — Simulador de politica crediticia\n\n")
    lines.append("## Supuestos economicos (S5)\n\n")
    econ = report["economic_config"]
    lines.append(f"- LGD: {econ['lgd']:.0%} (recupero {1 - econ['lgd']:.0%})\n")
    lines.append(f"- Costo de originacion: {econ['origination_cost_rate']:.2%} del principal aprobado\n")
    lines.append(f"- Costo de revision manual: {econ['review_cost_rate']:.2%} del principal revisado\n")
    lines.append(
        f"- Efectividad de revision: sensibilidad {econ['review_sensitivity']:.0%}, "
        f"especificidad {econ['review_specificity']:.0%}\n"
    )
    lines.append(
        "- Precio por riesgo: sobretasa anual por banda de PD, con PD fija. "
        "Bandas por defecto (ilustrativas): "
    )
    bands = ", ".join(
        f"PD <= {b['upper_pd']:.0%}: +{b['annual_rate_addon']:.0%}"
        for b in econ["pricing_bands"]
    )
    lines.append(bands + "\n")
    lines.append(
        "- Fuera de la v1: amortizacion mensual, descuento de flujos, prepago, "
        "pagos parciales y costo de fondeo separado.\n\n"
    )

    lines.append("## Umbral inicial por barrido en calibracion (S10/S11)\n\n")
    sweep = report["calibration_sweep"]
    lines.append(f"- Umbral ganador `t*`: **{sweep['best_threshold']:.4f}**\n")
    lines.append(f"- Ganancia esperada simulada en calibracion: {_fmt_money(sweep['best_profit'])}\n")
    lines.append(
        f"- Tasa de aprobacion en calibracion con `t*`: "
        f"{sweep['best_summary']['approval_rate']:.2%}\n"
    )
    lines.append(
        "- La banda inicial de revision es `t* ± 5` puntos porcentuales, "
        "recortada a [0, 100%].\n\n"
    )

    lines.append("## Politicas evaluadas en test (evaluacion unica)\n\n")
    lines.append(
        "| Politica | Aprobacion | Revision | Intereses | Perdidas | "
        "Originacion | Revision costo | Ganancia |\n"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for name, result in report["test_policies"].items():
        s = result["summary"]
        lines.append(
            f"| {POLICY_LABELS.get(name, name)} | {s['approval_rate']:.2%} | "
            f"{s['review_rate']:.2%} | {_fmt_money(s['total_interest'])} | "
            f"{_fmt_money(s['total_losses'])} | {_fmt_money(s['total_origination_cost'])} | "
            f"{_fmt_money(s['total_review_cost'])} | {_fmt_money(s['total_profit'])} |\n"
        )

    lines.append("\n## Distribucion por segmento (test)\n")
    for name, result in report["test_policies"].items():
        lines.append(f"\n### {POLICY_LABELS.get(name, name)}\n")
        for seg_col, values in result["segment_distribution"].items():
            lines.append(f"\n#### {seg_col}\n")
            lines.append(
                "| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |\n"
            )
            lines.append("|---|---:|---:|---:|---:|---:|\n")
            for label, entry in values.items():
                lines.append(
                    f"| {label} | {entry['count']} | {entry['approval_rate']:.2%} | "
                    f"{entry['review_rate']:.2%} | {entry['share_of_approved']:.2%} | "
                    f"{_fmt_money(entry['profit'])} |\n"
                )

    lines.append("\n## Limitaciones declaradas\n\n")
    for note in report["limitations"]:
        lines.append(f"- {note}\n")
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T5 credit policy simulator")
    parser.add_argument("--data", default="data/synthetic_credit_risk.parquet")
    parser.add_argument(
        "--predictions", default="data/processed/t4_predictions.parquet"
    )
    parser.add_argument("--t4-report", default="reports/t4/model_report.json")
    parser.add_argument("--reports-dir", default="reports/t5")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(args.t4_report, "r", encoding="utf-8") as fh:
        t4_report = json.load(fh)
    portfolios = load_policy_portfolios(
        args.data, args.predictions, t4_report["segment_bins"]
    )

    economy = EconomicConfig()
    sweep_config = SweepConfig()
    defaults = PolicyDefaults()

    # Threshold sweep only on the calibration split (S10).
    sweep = select_optimal_threshold(
        portfolios["calib"],
        economy=economy,
        sweep_config=sweep_config,
        pricing_enabled=defaults.pricing_enabled,
    )
    t_star = sweep.best_threshold
    half_width = defaults.review_band_half_width
    lower = max(0.0, t_star - half_width)
    upper = min(1.0, t_star + half_width)

    policy_specs = {
        "approve_all": PolicySpec(kind="approve_all", pricing_enabled=False),
        "threshold_t_star": PolicySpec(
            kind="threshold", threshold=t_star, pricing_enabled=False
        ),
        "review_band": PolicySpec(
            kind="review_band",
            lower_threshold=lower,
            upper_threshold=upper,
            pricing_enabled=False,
        ),
        "risk_pricing_variant": PolicySpec(
            kind="threshold", threshold=t_star, pricing_enabled=True
        ),
    }
    test_policies = {}
    for name, spec in policy_specs.items():
        result = simulate_policy(portfolios["test"], spec, economy)
        test_policies[name] = result.to_dict()

    report = {
        "source": {
            "dataset": args.data,
            "predictions": args.predictions,
            "t4_report": args.t4_report,
            "selected_model": t4_report.get("selected_model"),
            "selected_calibration": t4_report.get("selected_calibration"),
        },
        "economic_config": asdict(economy),
        "policy_defaults": asdict(defaults),
        "initial_threshold": {
            "t_star": t_star,
            "review_lower": lower,
            "review_upper": upper,
            "review_half_width": half_width,
        },
        "calibration_sweep": sweep.to_dict(),
        "test_policies": test_policies,
        "limitations": [
            "Modelo economico simplificado v1: interes simple por plazo completo, sin amortizacion mensual, sin descuento de flujos, sin prepago ni pagos parciales, y sin costo de fondeo separado.",
            "La probabilidad de default del modelo se mantiene fija si se activa precio por riesgo (sin retroalimentacion tasa -> PD).",
            "La revision manual usa sensibilidad y especificidad supuestas y editables, con muestreo reproducible por semilla; no representa desempeno real de revisores.",
            "Los valores economicos por defecto son ilustrativos y editables; no representan valores de mercado.",
            "Los datos son sinteticos y el scoring no es apto para decisiones crediticias reales (S6).",
            "El barrido de umbral se hizo solo en calibracion; las politicas de test se definieron antes de evaluar test.",
        ],
    }

    (reports_dir / "policy_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_markdown_report(reports_dir / "policy_report.md", report)

    print(
        f"[T5] t* (calibracion) = {t_star:.4f} | "
        f"ganancia calibracion = {sweep.best_profit:,.2f}"
    )
    print(
        "[T5] Politicas en test: "
        f"aprobar todos={test_policies['approve_all']['summary']['total_profit']:,.2f}, "
        f"umbral t*={test_policies['threshold_t_star']['summary']['total_profit']:,.2f}, "
        f"revision={test_policies['review_band']['summary']['total_profit']:,.2f}, "
        f"precio por riesgo={test_policies['risk_pricing_variant']['summary']['total_profit']:,.2f}"
    )
    print(f"[T5] Wrote reports to {reports_dir}")


if __name__ == "__main__":
    main()
