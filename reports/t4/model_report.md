# T4 — EDA, modelado comparativo y calibración
## Partición
- Entrenamiento: 120000 filas, default rate 14.8983%
- Calibración/selección: 40000 filas, default rate 14.8975%
- Test final: 40000 filas, default rate 14.8975%
## Comparación en calibración
| Modelo | Calibración | Brier | LogLoss | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|
| LightGBM | sigmoid | 0.11159 | 0.36978 | 0.73907 | 0.37154 |
| LogisticRegression | sigmoid | 0.11159 | 0.36989 | 0.73856 | 0.37282 |
| XGBoost | sigmoid | 0.11160 | 0.36980 | 0.73907 | 0.37128 |
| GradientBoosting | sigmoid | 0.11175 | 0.37023 | 0.73874 | 0.36918 |
| RandomForest | sigmoid | 0.11220 | 0.37195 | 0.73411 | 0.36490 |

## Modelo seleccionado
- Modelo: **LightGBM**
- Calibración: **sigmoid**
- Calibración (out-of-fold): Brier 0.11159, LogLoss 0.36978, ROC-AUC 0.73907, PR-AUC 0.37154
- Test final (una sola evaluación): Brier 0.11177, LogLoss 0.37038, ROC-AUC 0.73777, PR-AUC 0.37210
- ECE en test: 0.00451

## Calibración por método (calibración out-of-fold)
| Modelo | Método | Brier | LogLoss | ECE |
|---|---|---:|---:|---:|
| LogisticRegression | sigmoid | 0.11159 | 0.36989 | 0.00461 |
| LogisticRegression | isotonic | 0.11177 | 0.37281 | 0.00254 |
| RandomForest | sigmoid | 0.11220 | 0.37195 | 0.00274 |
| RandomForest | isotonic | 0.11226 | 0.37384 | 0.00095 |
| GradientBoosting | sigmoid | 0.11175 | 0.37023 | 0.00543 |
| GradientBoosting | isotonic | 0.11182 | 0.37212 | 0.00140 |
| XGBoost | sigmoid | 0.11160 | 0.36980 | 0.00302 |
| XGBoost | isotonic | 0.11180 | 0.37204 | 0.00324 |
| LightGBM | sigmoid | 0.11159 | 0.36978 | 0.00224 |
| LightGBM | isotonic | 0.11171 | 0.37111 | 0.00191 |

## Chequeos por segmento (test, modelo seleccionado)

### employment_type
| Segmento | N | Brier | ROC-AUC | PD media | Tasa observada | ECE |
|---|---:|---:|---:|---:|---:|---:|
| full_time | 24857 | 0.09797 | 0.72631 | 0.1244 | 0.1234 | 0.00564 |
| part_time | 4032 | 0.13888 | 0.71331 | 0.1784 | 0.1920 | 0.01655 |
| retired | 2775 | 0.10042 | 0.71594 | 0.1148 | 0.1254 | 0.01169 |
| self_employed | 5248 | 0.12326 | 0.72535 | 0.1684 | 0.1683 | 0.00983 |
| unemployed | 3088 | 0.17805 | 0.71096 | 0.2837 | 0.2869 | 0.02129 |

### income_band
| Segmento | N | Brier | ROC-AUC | PD media | Tasa observada | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 7945 | 0.14331 | 0.74016 | 0.2031 | 0.2115 | 0.01064 |
| Q2 | 8008 | 0.10380 | 0.73386 | 0.1324 | 0.1350 | 0.00554 |
| Q3 | 8081 | 0.10176 | 0.71757 | 0.1288 | 0.1287 | 0.00648 |
| Q4 | 8095 | 0.10624 | 0.72928 | 0.1332 | 0.1361 | 0.00743 |
| Q5 | 7870 | 0.10394 | 0.72776 | 0.1393 | 0.1341 | 0.00896 |

### age_band
| Segmento | N | Brier | ROC-AUC | PD media | Tasa observada | ECE |
|---|---:|---:|---:|---:|---:|---:|
| 18-30 | 6875 | 0.12632 | 0.73554 | 0.1762 | 0.1763 | 0.00684 |
| 30-40 | 11337 | 0.11623 | 0.73424 | 0.1556 | 0.1559 | 0.00623 |
| 40-50 | 11862 | 0.11000 | 0.73532 | 0.1405 | 0.1445 | 0.00951 |
| 50-60 | 7077 | 0.09985 | 0.72425 | 0.1286 | 0.1276 | 0.00773 |
| 60-75 | 2849 | 0.09580 | 0.77096 | 0.1184 | 0.1271 | 0.01686 |
