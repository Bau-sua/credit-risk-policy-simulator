# Credit Risk — PD y simulador de políticas de aprobación

Proyecto de riesgo crediticio con datos sintéticos: estima la probabilidad de default (PD) de un solicitante y simula políticas de aprobación para observar su impacto económico en la cartera.

> **Pregunta de negocio:** ¿Cómo podemos estimar la probabilidad de default de un solicitante y definir políticas de aprobación que maximicen la rentabilidad ajustada al riesgo?

> **Límite de uso:** los datos son sintéticos y el scoring **no es apto para decisiones crediticias reales** (S6). Ver [limitaciones](docs/limitations.md).

## Entregable principal

Una herramienta **Streamlit** que permite elegir un threshold de riesgo y observar qué ocurre con la cartera:

**Demo en vivo:** https://credit-risk-policy.streamlit.app/

- Inglés por defecto.
- Selector `Language / Idioma` para cambiar toda la interfaz a español.
- Políticas: umbral único, banda de revisión manual y aprobar todos.
- Variante opcional de precio por riesgo (apagada por defecto).
- Supuestos económicos editables, comparación de políticas y distribución por segmentos.

## Inicio rápido

Requisitos: `uv` y Python 3.14 (gestionado por `uv`).

```bash
uv sync
uv run pytest -q
uv run streamlit run app.py
```

Resultado esperado de tests: **76 passed**.

Para regenerar todo el pipeline:

```bash
uv run python -m src.fcr.data.generator   # datos sintéticos (~200k, default ~14,9%)
uv run python -m src.fcr.modeling.run_t4  # EDA, modelos, calibración y selección
uv run python -m src.fcr.simulation.run_t5 # barrido de umbral y políticas en test
uv run streamlit run app.py               # dashboard
```

Detalle paso a paso en [docs/reproduction.md](docs/reproduction.md).

## Resultados principales

### Modelo seleccionado (T4)

**LightGBM + calibración sigmoide**, elegido por Brier/log-loss en calibración. El test se evaluó una sola vez.

| Conjunto | Brier | LogLoss | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Calibración (OOF) | 0,11159 | 0,36978 | 0,73907 | 0,37154 |
| Test final | 0,11177 | 0,37038 | 0,73777 | 0,37210 |

ECE en test: **0,00451**.

### Simulador de políticas (T5)

Economía v1 simplificada: LGD 70%, costo de originación 1%, costo de revisión 0,5%, sensibilidad/especificidad de revisión 70%; interés simple por plazo; sin amortización mensual, descuento ni costo de fondeo.

Umbral inicial por barrido en calibración: **`t* = 0,33`**. Banda inicial de revisión: **`[0,28, 0,38]`** (`t* ± 5 pp`).

| Política en test | Aprobación | Revisión | Ganancia |
|---|---:|---:|---:|
| Aprobar todos | 100,00% | 0,00% | 138.437.210 |
| Umbral único `t*` | 91,22% | 0,00% | 142.468.224 |
| Banda de revisión manual | 91,16% | 5,85% | 145.696.870 |
| Umbral `t*` + precio por riesgo | 91,22% | 0,00% | 204.953.411 |

El precio por riesgo es una variante opcional con PD fija; ver sus límites en [docs/limitations.md](docs/limitations.md).

## Documentación

- [Metodología](docs/methodology.md): generador sintético, partición 60/20/20, modelos, calibración, economía y políticas.
- [Limitaciones y uso responsable](docs/limitations.md): límites de datos, fairness, modelado, calibración, economía v1 y dashboard.
- [Reproducción](docs/reproduction.md): requisitos, comandos, artefactos esperados, semillas y solución de problemas.
- [Brief para el agente de portafolio](docs/portfolio-agent-brief.md): identidad, resultados, demo y pasos de deploy a Streamlit Cloud.
- [Decisiones y bitácora](odd/tasks/credit-risk.md): especificaciones S1–S11 y registro de avance.
- [Brief original](base.md).

## Estructura del repo

```text
app.py                         # Entry point de Streamlit
src/fcr/
  data/generator.py            # Generador sintético configurable
  modeling/
    eda.py                     # EDA reproducible
    train.py                   # Split, modelos, calibración, métricas y segmentos
    run_t4.py                  # Runner de T4
  simulation/
    simulator.py               # Economía S5 y políticas S10
    run_t5.py                  # Runner de T5
  app/
    service.py                 # Carga de artefactos y simulación para la UI
    i18n.py                    # Textos inglés/español (inglés por defecto)
    streamlit_app.py           # Interfaz Streamlit
tests/                         # Tests de generador, EDA, modelado, simulador y app
reports/t4/, reports/t5/       # Reportes JSON y Markdown
data/                          # Datos sintéticos y predicciones procesadas
models/                        # Modelo seleccionado
docs/                          # Documentación de cierre
```

## Estado

- T1–T7 completados.
- Suite de tests: **76 passed** con `uv run pytest -q`.
- Dashboard verificado con tests de UI (`AppTest`) y smoke test de servidor HTTP 200.
