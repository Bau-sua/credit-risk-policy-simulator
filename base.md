
# Riesgo crediticio y predicción de incumplimiento (Credit Risk)

Problema de negocio

Una fintech ofrece préstamos. Necesita estimar la probabilidad de que una persona incumpla el pago. Si aprueba a demasiados clientes riesgosos, pierde dinero. Si rechaza a demasiados buenos clientes, pierde oportunidades comerciales.

### **La pregunta que responde**

> **¿Cómo podemos estimar la probabilidad de default de un solicitante y definir políticas de aprobación que maximicen la rentabilidad ajustada al riesgo?**
> 

Este es un problema mucho más interesante que simplemente "clasificar personas como buenas o malas". El modelo es parte de una decisión económica.

### **Datos necesarios**

| Variable | Descripción |
| --- | --- |
| `customer_id` | Identificador |
| `age` | Edad |
| `income` | Ingreso mensual |
| `employment_type` | Tipo de empleo |
| `employment_years` | Antigüedad laboral |
| `loan_amount` | Monto solicitado |
| `loan_term` | Plazo |
| `interest_rate` | Tasa |
| `debt_to_income` | Relación deuda/ingreso |
| `credit_history_months` | Antigüedad crediticia |
| `previous_defaults` | Historial de incumplimiento |
| `payment_history` | Historial de pagos |
| `default_label` | Incumplimiento futuro |

### **¿De dónde provendrían los datos reales?**

- Solicitudes de crédito.
- Historial de pagos.
- Sistemas de scoring.
- Burós de crédito.
- Información de ingresos y empleo.
- Sistemas de originación de préstamos.

Datasets de referencia:

- Kaggle: Home Credit Default Risk.
- UCI Machine Learning Repository: buscar `Default of Credit Card Clients`.
- Kaggle: buscar `loan default prediction`, `credit risk dataset`.

### **Cómo sintetizaría los datos**

Generaría entre 50.000 y 200.000 solicitantes.

Los perfiles podrían tener relaciones lógicas:

- Menores ingresos → generalmente menor capacidad de pago.
- Mayor deuda sobre ingreso → riesgo potencialmente mayor.
- Historial de atrasos → riesgo mayor.
- Mayor estabilidad laboral → potencialmente menor riesgo.
- Monto solicitado excesivo respecto al ingreso → mayor riesgo.

Pero no haría que todas las relaciones fueran perfectamente determinísticas. Debe existir incertidumbre, correlaciones y excepciones.

Además, **evitaría introducir variables sensibles o proxies discriminatorios sin un análisis de fairness explícito**, y no presentaría un scoring sintético como un modelo apto para tomar decisiones crediticias reales.

### **Modelos**

- Logistic Regression, fundamental como baseline interpretable.
- Random Forest.
- Gradient Boosting.
- XGBoost / LightGBM.
- Calibración de probabilidades.

### **Métricas**

- ROC-AUC.
- PR-AUC.
- Recall para clientes en default.
- Precision.
- Brier Score.
- Calibration curve.
- Expected loss.

### **La parte que lo vuelve realmente bueno**

Construir una simulación de política crediticia.

Por ejemplo, evaluar:

- Aprobar todos los clientes.
- Aprobar clientes por debajo de determinado riesgo.
- Cambiar la tasa o monto según riesgo, dentro de un marco de evaluación apropiado.
- Derivar clientes a revisión manual.
- Rechazar solicitudes de riesgo alto.

Y comparar:

- Ingresos por intereses.
- Pérdidas por default.
- Costos operativos.
- Rentabilidad estimada.
- Tasa de aprobación.
- Distribución de aprobaciones entre segmentos.

### **Entregable final**

Una herramienta de análisis que permita seleccionar un threshold de riesgo y observar qué ocurre con la cartera.