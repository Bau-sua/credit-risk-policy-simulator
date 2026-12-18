---
title_es: "Credit Risk: probabilidad de default y simulador de políticas de aprobación"
title_en: "Credit Risk: Default Probability & Credit Policy Simulator"
slug: credit-risk-policy-simulator
status: deployed
year: 2026
role: "Data Science / Machine Learning — end-to-end project (data generation, modeling, calibration, policy simulation, Streamlit app)"
live_url: https://credit-risk-policy.streamlit.app/
repo_url: https://github.com/Bau-sua/credit-risk-policy-simulator
main_file: app.py
deploy_target: Streamlit Community Cloud
python_version_deploy: "3.14"
language_default: en
languages_ui: [en, es]
sector: Fintech / Credit Risk
tags: [credit-risk, default-probability, pd, calibration, lightgbm, xgboost, scikit-learn, streamlit, policy-simulation, synthetic-data, fairness, profit-maximization]
---

# Brief para el agente de portafolio — Credit Risk

> Documento fuente para publicar este proyecto en el portafolio. Los campos
> `live_url` y `repo_url` se completan tras el deploy (ver §8). Todo lo demás
> está verificado contra el repo y los reportes T4/T5.

## 1. Identidad del proyecto

| Campo | Valor |
|---|---|
| Nombre | Credit Risk — PD y simulador de políticas de aprobación |
| Tipo | Herramienta interactiva de análisis (Streamlit) + pipeline ML reproducible |
| Datos | Sintéticos generados por código (200.000 solicitantes, ~14,9% de default) |
| Entregable principal | App Streamlit: elegir un threshold de riesgo y observar el impacto en la cartera |
| Estado | T1–T7 completados; 76 tests en verde; pendiente solo el deploy público |

**Tagline (EN):** Estimate default probability and simulate credit approval policies to maximize risk-adjusted profit — interactively, in Streamlit.

**Tagline (ES):** Estimá la probabilidad de default y simulá políticas de aprobación crediticia para maximizar la ganancia ajustada al riesgo, en forma interactiva.

## 2. Problema y solución

**Problema.** En originación crediticia, aprobar todo deja ganancia sobre la mesa
(préstamos perdedores incluidos) y rechazar de más destruye volumen rentable. La decisión
correcta no es un modelo con buen AUC: es una **política** —qué riesgo aprobar,
qué derivar a revisión manual y a qué precio— evaluada en términos económicos.

**Solución.** Este proyecto construye el circuito completo:

1. Generador sintético correlacionado y reproducible (sin datos reales sensibles).
2. Modelado comparativo con calibración de probabilidades (la PD debe ser un
   número interpretable: "23% de probabilidad de default", no solo un ranking).
3. Simulador económico parametrizado de políticas de aprobación.
4. Herramienta Streamlit bilingüe (inglés por defecto, español seleccionable)
   donde se mueve el threshold o la banda de revisión y se ve el impacto
   económico y por segmentos en tiempo real.

**Pregunta de negocio:** ¿Cómo podemos estimar la probabilidad de default de un
solicitante y definir políticas de aprobación que maximicen la rentabilidad
ajustada al riesgo?

## 3. Cómo se usa (recorrido de la demo)

1. La app abre con la política de umbral único en `t* = 0,33`, el umbral óptimo
   derivado de un barrido de ganancia sobre el conjunto de calibración.
2. Se mueve el slider de threshold: se actualizan ganancia, aprobación,
   intereses, pérdidas y costos en vivo.
3. Se cambia a **banda de revisión manual** `[0,28 – 0,38]`: los casos
   intermedios se derivan a revisión humana (costo y efectividad configurables).
4. Se activan los supuestos económicos editables (LGD, costos, sensibilidad/
   especificidad de la revisión) y la variante opcional de **precio por riesgo**.
5. Se inspecciona el impacto por segmento: tipo de empleo, banda de ingreso y
   banda etaria.
6. Se cambia el idioma a español desde el selector `Language / Idioma`.

**Guion de demo de 60 segundos para el agente:** (1) mostrar la vista inicial
con `t*` marcado; (2) bajar el threshold a ~0,10 → la ganancia cae; (3) subirlo
a ~0,60 → la ganancia también cae: el óptimo existe y se ve; (4) activar la
banda de revisión → la ganancia supera al umbral único; (5) cambiar a español.

## 4. Resultados verificados

### Modelo seleccionado (T4)

LightGBM + calibración sigmoide, elegido por Brier/log-loss en calibración.
El test final (20%) se evaluó una sola vez, después de definir todo.

| Conjunto | Brier | Log-loss | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Calibración (OOF) | 0,11159 | 0,36978 | 0,73907 | 0,37154 |
| Test final | 0,11177 | 0,37038 | 0,73777 | 0,37210 |

ECE en test: **0,00451** (probabilidades bien calibradas: lo predicho ≈ lo observado).

Modelos comparados: regresión logística (mini-batches/epochs), Random Forest,
Gradient Boosting, XGBoost y LightGBM. Partición estratificada 60/20/20;
preprocesamiento ajustado solo en entrenamiento; calibración sigmoidal e
isotónica comparadas con cross-fitting dentro de calibración.

### Simulador de políticas (T5, economía v1 simplificada)

LGD 70% · costo de originación 1% · costo de revisión 0,5% ·
sensibilidad/especificidad de revisión 70% · interés simple según monto, tasa y plazo.

| Política en test | Aprobación | Revisión | Ganancia |
|---|---:|---:|---:|
| Aprobar todos | 100,00% | 0,00% | 138.437.210 |
| Umbral único `t* = 0,33` | 91,22% | 0,00% | 142.468.224 |
| Banda de revisión manual `[0,28–0,38]` | 91,16% | 5,85% | 145.696.870 |
| Umbral `t*` + precio por riesgo (opcional) | 91,22% | 0,00% | 204.953.411 |

Lectura para el portafolio: la banda de revisión manual gana **+7,26 M** sobre
aprobar todos y **+3,23 M** sobre el umbral único, rescatando casos rentables
que viven en la zona gris. El precio por riesgo es una variante opcional con
PD fija (ver limitaciones).

## 5. Stack tecnológico

| Capa | Tecnología |
|---|---|
| Lenguaje / entorno | Python 3.14, `uv` (lockfile versionado) |
| Datos | pandas 3.1.2, NumPy 2.5.5, Parquet |
| ML | scikit-learn 1.10.0, XGBoost 3.4.1, LightGBM 4.7.0 |
| App | Streamlit 1.68.0 (Community Cloud) |
| Testing | pytest 9.2.0 — 76 tests (generador, EDA, modelado, simulador y UI con `AppTest`) |
| Docs | Markdown: metodología, limitaciones y reproducción |

## 6. Arquitectura del repo (mapa para el agente)

```text
app.py                              # Entrypoint Streamlit (deploy: main file)
src/fcr/
  data/generator.py                 # Generador sintético configurable y reproducible
  modeling/{eda,train,run_t4}.py    # EDA, split 60/20/20, modelos, calibración
  simulation/{simulator,run_t5}.py  # Economía S5, políticas S10, barrido de umbral
  app/{service,i18n,streamlit_app}  # Carga de artefactos, i18n EN/ES, UI
data/processed/t4_predictions.parquet
models/t4_selected_model.joblib     # (entrenamiento; la app usa predicciones guardadas)
reports/t4/, reports/t5/            # Reportes JSON + Markdown
docs/{methodology,limitations,reproduction}.md
odd/tasks/credit-risk.md            # Especificaciones S1–S11 y bitácora de decisiones
requirements.txt                    # Dependencias runtime para Streamlit Cloud
```

Flujo de datos: generador → EDA/modelado (T4) → barrido y políticas (T5) →
app (T6) carga los artefactos guardados; **no reentrena en runtime**.

## 7. Metodología en cinco bullets (copy listo para el portafolio)

- Generador sintético correlacionado: la edad limita las antigüedades laboral
  y crediticia; el empleo define ingreso y estabilidad; la PD latente mezcla
  deuda/ingreso, atrasos y defaults previos con ruido no observable.
- Anti-fuga por diseño: `interest_rate` no entra en la PD latente y la edad no
  tiene efecto directo sobre el riesgo (solo vía correlaciones, chequeada por
  banda etaria en fairness).
- Selección de modelo por calidad probabilística (Brier/log-loss), no por AUC;
  calibración sigmoidal vs isotónica con cross-fitting; test tocado una vez.
- Umbral inicial `t*` derivado de maximizar ganancia económica en calibración,
  no un número a dedo; banda de revisión inicial `t* ± 5 pp`.
- Todo parametrizado y testeado: configuración económica en un solo lugar,
  76 tests que incluyen invariantes del generador y smoke de UI.

## 8. Deploy (Streamlit Community Cloud) — pasos y campos pendientes

El repo está deploy-ready: `requirements.txt` (solo dependencias runtime) fue
probado en un entorno limpio —la app carga los artefactos y reproduce la
ganancia T5 exacta. Falta únicamente el alta con la cuenta del autor:

1. Repo GitHub creado y pusheado: https://github.com/Bau-sua/credit-risk-policy-simulator (rama `master`). `repo_url` ya está completo en el frontmatter.
2. En [share.streamlit.io](https://share.streamlit.io): **New app** → repo,
   rama `master`, main file `app.py`.
3. **Advanced settings → Python version: 3.14** (las versiones fijadas de
   numpy/pandas/streamlit requieren Python ≥3.11; el proyecto usa 3.14).
4. App deployed by the author at https://credit-risk-policy.streamlit.app/ (verified HTTP 200 on 2026-12-18).
5. `live_url` completado en este documento, enlazado desde el README y seteado como homepage del repo GitHub.

**Capturas recomendadas para el portafolio** (tras el deploy): vista inicial
con `t*`; banda de revisión activa; pestañas de segmentos; UI en español.

## 9. Limitaciones y uso responsable (declarar siempre)

- **Datos sintéticos:** ilustrativos; el modelo **no es apto para decisiones
  crediticias reales**. Sin atributos sensibles ni proxies discriminatorios.
- Economía v1 simplificada: sin amortización mensual, descuento de flujos,
  prepago, pagos parciales ni costo de fondeo.
- Precio por riesgo con PD fija: no modela retroalimentación tasa → default.
- La efectividad de la revisión manual (70%/70%) es un supuesto editable.
- Ver detalle completo en [`docs/limitations.md`](limitations.md).

## 10. Copy corto sugerido

**Card (2 líneas):** Credit-risk PD model + interactive Streamlit policy
simulator. Calibrated LightGBM (test Brier 0.1118, ECE 0.0045) over 200k
synthetic applicants; a profit-swept threshold (t*=0.33) and a manual-review
band beat approve-all by +7.3M in simulated profit.

**Keywords:** credit risk · probability of default · model calibration ·
LightGBM · XGBoost · Streamlit · policy simulation · synthetic data ·
fairness · reproducible ML pipeline
