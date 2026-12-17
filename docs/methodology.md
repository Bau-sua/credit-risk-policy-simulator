# Metodología

Este documento describe cómo se construyó el proyecto Credit Risk: datos sintéticos, modelado, calibración, simulador económico y herramienta de análisis. Las decisiones funcionales originales están registradas en `base.md` y en `odd/tasks/credit-risk.md` (S1–S11).

## 1. Objetivo

Estimar la probabilidad de default (PD) de un solicitante y simular políticas de aprobación que maximicen la rentabilidad ajustada al riesgo. El modelo es una parte de la decisión económica, no el entregable final por sí solo.

## 2. Datos sintéticos

El generador está en `src/fcr/data/generator.py` y se configura con `GeneratorConfig`.

Parámetros principales:

- 200.000 solicitantes.
- Tasa de default objetivo: 14% global (observado en la muestra: ~14,9%).
- Semilla: 42.
- Horizonte: incumplimiento en algún momento durante el plazo contratado.

La generación es ordenada y correlacionada:

- Edad → antigüedad laboral y antigüedad crediticia.
- Tipo de empleo → ingreso y estabilidad.
- Ingreso → monto solicitado y deuda/ingreso.
- Deuda/ingreso → atrasos recientes y defaults previos.

La probabilidad latente se construye en escala log-odds. Aumenta con deuda/ingreso, monto/ingreso, atrasos, defaults previos y plazo; disminuye con estabilidad laboral, antigüedad laboral y antigüedad crediticia. Incluye ruido individual no observable.

Decisiones anti-fuga y de fairness:

- `interest_rate` no es causa directa de la probabilidad latente. Se reserva para la economía del préstamo y el precio por riesgo.
- La edad no tiene efecto directo en el riesgo; solo actúa vía correlaciones.
- No se generan variables sensibles ni proxies discriminatorios artificiales.
- `payment_history` representa atrasos en los últimos 12 meses.

La etiqueta se genera como `Bernoulli(p)` y se ajusta el intercepto si la tasa observada se aleja del objetivo.

## 3. Análisis exploratorio y segmentos

`src/fcr/modeling/eda.py` produce `reports/t4/eda_summary.json` con distribuciones, faltantes, tasas de default por segmento, correlaciones y chequeos de fuga.

Las bandas de ingreso son quintiles calculados **solo con entrenamiento**. Si un valor de calibración o test queda fuera del rango de entrenamiento, se asigna a la primera o última banda (`clip` en `assign_segments`). Las bandas etarias son fijas: 18–30, 30–40, 40–50, 50–60, 60–75.

## 4. Partición y preprocesamiento

Partición estratificada por `default_label`:

- 60% entrenamiento (120.000).
- 20% calibración/selección (40.000).
- 20% test final (40.000).

Reglas:

- El preprocesamiento se ajusta solo con entrenamiento.
- Variables numéricas se estandarizan.
- `employment_type` se codifica con one-hot.
- `default_label` y `default_probability` quedan excluidas de las features.
- El test se evalúa una sola vez, para el modelo seleccionado.

## 5. Modelos y régimen de entrenamiento

Se comparan los modelos del brief:

1. Regresión logística con mini-batches y múltiples epochs (SGD con log-loss).
2. Random Forest (full-batch).
3. Gradient Boosting de scikit-learn (rondas secuenciales).
4. XGBoost (rondas secuenciales con early stopping).
5. LightGBM (rondas secuenciales con early stopping).

El corte temprano usa una validación interna sacada del propio entrenamiento. Nunca se usa calibración ni test para entrenar o cortar épocas/rondas. La regresión logística elige el número de épocas con esa validación interna y luego reentrena con todo el entrenamiento.

## 6. Calibración

Se comparan dos métodos:

- **Sigmoide** (tipo Platt): regresión logística sobre el logit de la probabilidad cruda.
- **Isotónica**: regresión monótona por tramos.

Para evitar comparar calibradores sobre los mismos datos con los que se ajustaron, se usa **K-fold cross-fitting dentro de calibración** (5 folds). Cada fold ajusta el calibrador con una parte y evalúa en la parte no vista. Con las probabilidades out-of-fold se calculan Brier, log-loss, curva de calibración y ECE.

El método ganador se reentrena con todas las predicciones de calibración. El modelo calibrado final se evalúa una vez en test.

## 7. Selección, métricas y chequeos

Criterio principal: menor Brier; desempate por log-loss. Criterio secundario: ROC-AUC/PR-AUC.

Chequeos por segmento en calibración y test:

- tipo de empleo;
- banda de ingreso;
- banda etaria.

Para cada segmento se reportan métricas, PD media, tasa observada, brecha de calibración y ECE.

Resultado: **LightGBM + calibración sigmoide**.

| Conjunto | Brier | LogLoss | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Calibración OOF | 0,11159 | 0,36978 | 0,73907 | 0,37154 |
| Test final | 0,11177 | 0,37038 | 0,73777 | 0,37210 |

ECE en test: 0,00451.

## 8. Modelo económico simplificado (v1)

Parámetros centralizados en `EconomicConfig` (`src/fcr/simulation/simulator.py`).

Fórmulas por solicitante:

- Si paga: `interés = principal × tasa_anual × plazo_meses / 12`.
- Si incumple: `pérdida = principal × LGD`.
- Si se aprueba: `costo_originación = principal × tasa_originación`.
- Si se revisa: `costo_revisión = principal × tasa_revisión`.
- `ganancia = interés - pérdida - costo_originación - costo_revisión`.

Valores por defecto (ilustrativos, editables):

- LGD 70% (recupero 30%).
- Costo de originación 1% del principal aprobado.
- Costo de revisión 0,5% del principal revisado.
- Sensibilidad de revisión 70%.
- Especificidad de revisión 70%.

Fuera de la v1: amortización mensual, descuento de flujos, prepago, pagos parciales y costo de fondeo separado.

## 9. Políticas simuladas

1. **Aprobar todos:** baseline.
2. **Umbral único:** aprobar si `PD ≤ umbral`; rechazar si supera.
3. **Banda de revisión manual:** aprobar bajo el límite inferior, revisar entre ambos límites, rechazar sobre el límite superior. La revisión usa sensibilidad/especificidad con muestreo reproducible por semilla.
4. **Precio por riesgo:** variante opcional que suma una sobretasa anual por banda de PD. La PD permanece fija (no hay retroalimentación tasa → PD).

Cada política reporta: ganancia, intereses, pérdidas, costos, tasa de aprobación, tasa de revisión, tasa de rechazo y distribución por segmento.

## 10. Barrido de umbral y defaults de la herramienta

El barrido evalúa 201 umbrales entre 0 y 1 **solo sobre calibración** y elige el que maximiza la ganancia simulada. Resultado: `t* = 0.33`.

La banda inicial es `t* ± 5` puntos porcentuales: `[0.28, 0.38]`, recortada a `[0, 1]`.

La app Streamlit:

- usa el modelo seleccionado en T4 y la cartera de test;
- arranca con el slider de umbral en `t*`, marcado como referencia;
- arranca con la banda `[0.28, 0.38]`;
- arranca con precio por riesgo apagado;
- permite editar supuestos económicos y compara políticas.

El test solo evalúa políticas definidas con controles elegidos antes de mirar test.
