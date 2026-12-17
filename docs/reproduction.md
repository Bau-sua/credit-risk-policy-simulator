# Reproducción

## Requisitos

- Python 3.14 (gestionado con `uv`).
- `uv` instalado.
- Versiones fijadas en `pyproject.toml` y `uv.lock`.

```toml
requires-python = ">=3.14,<3.15"
```

Stack principal: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, xgboost 3.4.1, lightgbm 4.7.0, streamlit 1.68.0, pytest 9.2.0.

## Preparación

Desde la raíz del repo:

```bash
uv sync
```

## Verificación de entorno y tests

```bash
uv run pytest -q
```

Resultado esperado observado: **76 passed**.

Si se quiere correr solo una suite:

```bash
uv run pytest -q tests/test_generator.py
uv run pytest -q tests/test_eda.py tests/test_modeling.py
uv run pytest -q tests/test_simulation.py
uv run pytest -q tests/test_app.py
```

## Reproducir el pipeline completo

El orden recomendado es: datos → T4 → T5 → app.

### 1. Generar datos sintéticos

```bash
uv run python -m src.fcr.data.generator
```

Salida esperada: 200.000 filas, default rate observado ~14,9%.

Artefactos:

- `data/synthetic_credit_risk.parquet`
- `data/synthetic_credit_risk.csv`

Nota: el generador usa semilla fija 42.

### 2. EDA, modelado y calibración (T4)

```bash
uv run python -m src.fcr.modeling.run_t4
```

Resultado esperado:

- Modelo seleccionado: **LightGBM + sigmoid**.
- Calibración OOF: Brier 0,11159; LogLoss 0,36978; ROC-AUC 0,73907; PR-AUC 0,37154.
- Test final: Brier 0,11177; LogLoss 0,37038; ROC-AUC 0,73777; PR-AUC 0,37210; ECE 0,00451.

Artefactos:

- `models/t4_selected_model.joblib`
- `data/processed/t4_predictions.parquet`
- `reports/t4/eda_summary.json`
- `reports/t4/model_report.json`
- `reports/t4/model_report.md`

### 3. Simulador de políticas (T5)

```bash
uv run python -m src.fcr.simulation.run_t5
```

Resultado esperado:

- `t*` de calibración: **0,3300**.
- Banda inicial: **[0,28, 0,38]**.
- Ganancia en test:
  - Aprobar todos: **138.437.209,84**
  - Umbral `t*`: **142.468.224,41**
  - Banda de revisión: **145.696.870,40**
  - Umbral `t*` + precio por riesgo: **204.953.411,12**

Artefactos:

- `reports/t5/policy_report.json`
- `reports/t5/policy_report.md`

### 4. Dashboard Streamlit (T6)

```bash
uv run streamlit run app.py
```

Abrir la URL local que muestra Streamlit (por defecto `http://localhost:8501`).

- Inglés es el idioma por defecto.
- El selector `Language / Idioma` en la barra lateral cambia toda la UI a español.
- La app necesita los artefactos de T4 y T5; si faltan, correr primero esos pasos.

Smoke test headless:

```bash
uv run streamlit run app.py --server.headless true --server.port 8502 --browser.gatherUsageStats false
```

Mientras corre, verificar `http://localhost:8502/` con HTTP 200 y luego detener el proceso.

## Estructura de artefactos

```text
data/
  synthetic_credit_risk.parquet
  synthetic_credit_risk.csv
  processed/
    t4_predictions.parquet
models/
  t4_selected_model.joblib
reports/
  t4/
    eda_summary.json
    model_report.json
    model_report.md
  t5/
    policy_report.json
    policy_report.md
```

## Determinismo y repetición de resultados

Semillas y configuración:

- Generador: semilla 42.
- Partición: semillas 42 y 43.
- Modelos: semilla 42.
- Cross-fitting de calibración: semilla 2026.
- Revisión manual en simulación: semilla 42.
- Barrido de umbral: 201 pasos entre 0 y 1.

Con las versiones fijadas en `uv.lock`, los resultados deberían repetirse. Puede haber diferencias numéricas mínimas por sistema operativo, CPU o cantidad de hilos por defecto en modelos con `n_jobs=-1`.

## Notas de entorno (Windows / Git Bash)

- Ejecutar los comandos desde la raíz del repo.
- Usar `uv run python -m ...` para los módulos; no depender del alias `python` del sistema.
- En Git Bash, evitar pasar rutas POSIX con `\` a herramientas nativas; usar rutas con `/` o `D:/...`.

## Solución de problemas

- **Falta un artefacto en la app:** correr T4 y T5 antes de `streamlit run`.
- **Falla `pytest` por import:** verificar `[tool.pytest.ini_options] pythonpath = ["."]` en `pyproject.toml` y correr desde la raíz.
- **Puerto ocupado:** cambiar `--server.port` o detener el proceso que escucha en ese puerto.
- **Resultados distintos a los documentados:** verificar versiones con `uv sync` y que no se hayan cambiado semillas o configuración en `GeneratorConfig`, `SplitConfig`, `ModelConfig`, `EconomicConfig` o `SweepConfig`.
