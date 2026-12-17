"""Reproducible T4 runner: EDA, model comparison, calibration, and artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.fcr.data.generator import load_dataset
from src.fcr.modeling.eda import build_eda_report, eda_report_to_json
from src.fcr.modeling.train import (
    ModelConfig,
    SplitConfig,
    print_summary_table,
    run_training_protocol,
    training_run_to_report,
)


def _write_markdown_report(
    path: Path,
    report: dict,
) -> None:
    lines: list[str] = []
    lines.append("# T4 — EDA, modelado comparativo y calibración\n")
    lines.append("## Partición\n")
    sizes = report["split_sizes"]
    rates = report["split_default_rates"]
    lines.append(
        f"- Entrenamiento: {sizes['train']} filas, default rate {rates['train']:.4%}\n"
        f"- Calibración/selección: {sizes['calib']} filas, default rate {rates['calib']:.4%}\n"
        f"- Test final: {sizes['test']} filas, default rate {rates['test']:.4%}\n"
    )
    lines.append("## Comparación en calibración\n")
    lines.append("| Modelo | Calibración | Brier | LogLoss | ROC-AUC | PR-AUC |\n")
    lines.append("|---|---|---:|---:|---:|---:|\n")
    models = report["models"]
    for name, m in sorted(models.items(), key=lambda item: item[1]["metrics_calib"]["brier"]):
        met = m["metrics_calib"]
        lines.append(
            f"| {name} | {m['selected_calibration']} | {met['brier']:.5f} | "
            f"{met['logloss']:.5f} | {met['roc_auc']:.5f} | {met['pr_auc']:.5f} |\n"
        )
    lines.append("\n## Modelo seleccionado\n")
    lines.append(f"- Modelo: **{report['selected_model']}**\n")
    lines.append(f"- Calibración: **{report['selected_calibration']}**\n")
    cal = report["metrics_calib_selected"]
    tst = report["test_metrics"]
    lines.append(
        f"- Calibración (out-of-fold): Brier {cal['brier']:.5f}, "
        f"LogLoss {cal['logloss']:.5f}, ROC-AUC {cal['roc_auc']:.5f}, "
        f"PR-AUC {cal['pr_auc']:.5f}\n"
    )
    lines.append(
        f"- Test final (una sola evaluación): Brier {tst['brier']:.5f}, "
        f"LogLoss {tst['logloss']:.5f}, ROC-AUC {tst['roc_auc']:.5f}, "
        f"PR-AUC {tst['pr_auc']:.5f}\n"
    )
    lines.append(
        f"- ECE en test: {report['test_curve']['ece']:.5f}\n"
    )
    lines.append("\n## Calibración por método (calibración out-of-fold)\n")
    lines.append("| Modelo | Método | Brier | LogLoss | ECE |\n")
    lines.append("|---|---|---:|---:|---:|\n")
    for name, m in models.items():
        for method, comp in m["calibration_comparison"].items():
            met = comp["metrics"]
            lines.append(
                f"| {name} | {method} | {met['brier']:.5f} | "
                f"{met['logloss']:.5f} | {comp['curve']['ece']:.5f} |\n"
            )
    lines.append("\n## Chequeos por segmento (test, modelo seleccionado)\n")
    for seg_col, values in report["test_segment_metrics"].items():
        lines.append(f"\n### {seg_col}\n")
        lines.append("| Segmento | N | Brier | ROC-AUC | PD media | Tasa observada | ECE |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
        for label, entry in values.items():
            auc = entry.get("roc_auc")
            auc_str = f"{auc:.5f}" if auc is not None else "n/a"
            lines.append(
                f"| {label} | {entry['count']} | {entry['brier']:.5f} | {auc_str} | "
                f"{entry['mean_pred']:.4f} | {entry['observed_rate']:.4f} | "
                f"{entry['ece']:.5f} |\n"
            )
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T4 modeling protocol")
    parser.add_argument("--data", default="data/synthetic_credit_risk.parquet")
    parser.add_argument("--reports-dir", default="reports/t4")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    models_dir = Path(args.models_dir)
    processed_dir = Path(args.processed_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    eda = build_eda_report(df)
    (reports_dir / "eda_summary.json").write_text(eda_report_to_json(eda), encoding="utf-8")

    run = run_training_protocol(df, SplitConfig(), ModelConfig())
    print_summary_table(run.results)
    report = training_run_to_report(run)
    (reports_dir / "model_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_markdown_report(reports_dir / "model_report.md", report)

    joblib.dump(run.selected_model, models_dir / "t4_selected_model.joblib")

    preds = pd.concat(
        [
            pd.DataFrame(
                {
                    "row_index": run.split.X_calib.index.to_numpy(),
                    "split": "calib",
                    "y_true": run.y_calib,
                    "pd": run.p_calib_oof,
                }
            ),
            pd.DataFrame(
                {
                    "row_index": run.split.X_test.index.to_numpy(),
                    "split": "test",
                    "y_true": run.y_test,
                    "pd": run.p_test,
                }
            ),
        ],
        ignore_index=True,
    )
    preds.to_parquet(processed_dir / "t4_predictions.parquet", index=False)
    print(f"[T4] Wrote reports to {reports_dir}")
    print(f"[T4] Wrote model to {models_dir / 't4_selected_model.joblib'}")
    print(f"[T4] Wrote predictions to {processed_dir / 't4_predictions.parquet'}")


if __name__ == "__main__":
    main()
