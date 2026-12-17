# Limitaciones, alcance y uso responsable

## 1. Límite de uso principal

Los datos son **sintéticos** y el scoring resultante **no es apto para tomar decisiones crediticias reales**. El proyecto es un ejercicio metodológico para estudiar cómo se conecta un modelo de PD con una política económica.

## 2. Límites de los datos sintéticos

- Las relaciones entre variables fueron definidas por quien construyó el generador; no surgen de evidencia de un mercado real.
- No hay dinámica temporal real, ciclos macroeconómicos, morosidad estacional ni cambios de comportamiento.
- No hay valores faltantes, errores de registro, fraude ni inconsistencias operativas.
- No se usan datos reales de burós, ingresos verificados ni historial de pagos real.
- La tasa de default objetivo (14%) es ilustrativa.

## 3. Fairness y uso responsable

- No se incluyeron atributos sensibles ni proxies discriminatorios artificiales.
- La edad no tiene efecto directo en el riesgo latente, solo correlaciones.
- Se chequea métrica y calibración por banda etaria, empleo e ingreso, pero **eso no equivale a un análisis formal de fairness**.
- En datos reales pueden aparecer proxies de atributos protegidos (código postal, tipo de empleo, historial, etc.).
- El precio por riesgo y las políticas de umbral pueden afectar de forma desigual a distintos grupos; cualquier uso real requiere auditoría de fairness, revisión legal y monitoreo.
- Un dataset sintético puede ocultar sesgos que aparecerían en datos reales.

## 4. Límites del modelado

- Se usó una única partición 60/20/20; no hay validación cruzada externa ni múltiples semillas de partición.
- No se hizo búsqueda extensa de hiperparámetros ni selección de características exhaustiva.
- Los modelos quedaron con rendimiento parecido: LightGBM gana por un margen muy chico en Brier/log-loss frente a Logistic Regression y XGBoost. La elección es sensible a variaciones pequeñas.
- No hay validación temporal hacia adelante (train en el pasado, test en el futuro).
- El test se usó una sola vez para evitar sobreajuste de selección, pero sigue siendo una muestra finita de 40.000 filas.
- No hay intervalos de confianza de las métricas ni bootstrap de la cartera.
- No se evaluó estabilidad de calibración ni monitoreo de drift.

## 5. Límites de la calibración

- La comparación sigmoide/isotónica usó cross-fitting dentro de calibración, pero el calibrador final se ajustó sobre toda calibración y se evaluó una vez en test.
- La calibración puede degradarse si cambian las tasas base o la mezcla de solicitantes.
- El ECE depende de la cantidad de bins y no reemplaza una revisión de la curva completa.
- No hay recalibración periódica ni monitoreo en producción.

## 6. Límites del modelo económico v1

- Interés simple durante todo el plazo; no hay cronograma de amortización mes a mes.
- No hay descuento de flujos ni costo de fondeo separado.
- No se modelan prepago, pagos parciales ni recuperos con distinto timing.
- LGD es constante (70%); en la realidad varía por préstamo, garantía y momento.
- Los costos de originación y revisión son porcentajes fijos ilustrativos.
- La revisión manual usa sensibilidad y especificidad supuestas, constantes e independientes del monto, plazo o perfil. El muestreo es reproducible por semilla, pero no representa desempeño real de revisores.
- Si se activa precio por riesgo, la PD se mantiene fija: no hay retroalimentación entre tasa, comportamiento de pago y demanda.
- La ganancia simulada no incluye restricciones de capital, liquidez, regulación, concentración de cartera ni costos fijos.

## 7. Límites del simulador de políticas y del dashboard

- Las políticas de test se definieron antes de evaluar test, pero el análisis repetido en la app es exploratorio.
- El barrido de umbral se hace solo en calibración; no hay garantía de que `t*` sea óptimo fuera de la muestra.
- Las diferencias de ganancia entre políticas pueden ser chicas frente a la incertidumbre del modelo económico.
- El dashboard usa artefactos locales precomputados; no tiene autenticación, gestión de usuarios, logging ni despliegue productivo.
- El cambio de modelo no está disponible en la UI; siempre se usa el modelo seleccionado en T4.

## 8. Qué haría falta antes de un uso real

1. Datos reales con controles de privacidad y calidad.
2. Validación temporal y en distintas poblaciones.
3. Auditoría formal de fairness y revisión legal.
4. Monitoreo de calibración, drift y desempeño.
5. Validación de negocio de los supuestos económicos (LGD, costos, tasas, revisión).
6. Análisis de sensibilidad e intervalos de confianza de las políticas.
7. Controles de seguridad, acceso, auditoría y explicabilidad para uso operativo.
