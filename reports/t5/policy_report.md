# T5 — Simulador de politica crediticia

## Supuestos economicos (S5)

- LGD: 70% (recupero 30%)
- Costo de originacion: 1.00% del principal aprobado
- Costo de revision manual: 0.50% del principal revisado
- Efectividad de revision: sensibilidad 70%, especificidad 70%
- Precio por riesgo: sobretasa anual por banda de PD, con PD fija. Bandas por defecto (ilustrativas): PD <= 5%: +0%, PD <= 10%: +2%, PD <= 15%: +4%, PD <= 20%: +7%, PD <= 30%: +10%, PD <= 100%: +15%
- Fuera de la v1: amortizacion mensual, descuento de flujos, prepago, pagos parciales y costo de fondeo separado.

## Umbral inicial por barrido en calibracion (S10/S11)

- Umbral ganador `t*`: **0.3300**
- Ganancia esperada simulada en calibracion: 146,567,488.06
- Tasa de aprobacion en calibracion con `t*`: 91.09%
- La banda inicial de revision es `t* ± 5` puntos porcentuales, recortada a [0, 100%].

## Politicas evaluadas en test (evaluacion unica)

| Politica | Aprobacion | Revision | Intereses | Perdidas | Originacion | Revision costo | Ganancia |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aprobar todos (baseline) | 100.00% | 0.00% | 209,283,382.30 | 64,494,012.54 | 6,352,159.91 | 0.00 | 138,437,209.84 |
| Umbral unico t* | 91.22% | 0.00% | 197,392,140.83 | 49,077,707.68 | 5,846,208.74 | 0.00 | 142,468,224.41 |
| Banda de revision manual | 91.16% | 5.85% | 198,451,834.13 | 46,746,504.31 | 5,842,259.79 | 166,199.62 | 145,696,870.40 |
| Umbral t* + precio por riesgo | 91.22% | 0.00% | 259,877,327.54 | 49,077,707.68 | 5,846,208.74 | 0.00 | 204,953,411.12 |

## Distribucion por segmento (test)

### Aprobar todos (baseline)

#### employment_type
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| full_time | 24857 | 100.00% | 0.00% | 62.14% | 103,302,743.35 |
| part_time | 4032 | 100.00% | 0.00% | 10.08% | 5,679,867.83 |
| retired | 2775 | 100.00% | 0.00% | 6.94% | 7,304,096.14 |
| self_employed | 5248 | 100.00% | 0.00% | 13.12% | 21,665,683.69 |
| unemployed | 3088 | 100.00% | 0.00% | 7.72% | 484,818.83 |

#### income_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| Q1 | 7946 | 100.00% | 0.00% | 19.86% | 7,268,567.12 |
| Q2 | 8008 | 100.00% | 0.00% | 20.02% | 20,803,731.43 |
| Q3 | 8081 | 100.00% | 0.00% | 20.20% | 28,424,353.86 |
| Q4 | 8095 | 100.00% | 0.00% | 20.24% | 33,538,710.98 |
| Q5 | 7870 | 100.00% | 0.00% | 19.68% | 48,401,846.46 |

#### age_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| 18-30 | 6875 | 100.00% | 0.00% | 17.19% | 20,475,807.79 |
| 30-40 | 11337 | 100.00% | 0.00% | 28.34% | 37,775,786.64 |
| 40-50 | 11862 | 100.00% | 0.00% | 29.65% | 41,995,690.51 |
| 50-60 | 7077 | 100.00% | 0.00% | 17.69% | 27,105,172.60 |
| 60-75 | 2849 | 100.00% | 0.00% | 7.12% | 11,084,752.30 |

### Umbral unico t*

#### employment_type
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| full_time | 24857 | 94.13% | 0.00% | 64.13% | 104,647,969.21 |
| part_time | 4032 | 88.72% | 0.00% | 9.80% | 6,254,633.19 |
| retired | 2775 | 95.57% | 0.00% | 7.27% | 7,423,323.09 |
| self_employed | 5248 | 89.42% | 0.00% | 12.86% | 23,156,432.98 |
| unemployed | 3088 | 70.17% | 0.00% | 5.94% | 985,865.94 |

#### income_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| Q1 | 7946 | 83.19% | 0.00% | 18.12% | 8,230,710.82 |
| Q2 | 8008 | 93.14% | 0.00% | 20.44% | 21,571,003.99 |
| Q3 | 8081 | 93.95% | 0.00% | 20.81% | 29,088,798.24 |
| Q4 | 8095 | 93.64% | 0.00% | 20.78% | 34,298,601.67 |
| Q5 | 7870 | 92.06% | 0.00% | 19.86% | 49,279,109.68 |

#### age_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| 18-30 | 6875 | 88.25% | 0.00% | 16.63% | 21,776,588.39 |
| 30-40 | 11337 | 90.57% | 0.00% | 28.14% | 38,872,839.05 |
| 40-50 | 11862 | 91.96% | 0.00% | 29.90% | 42,882,573.86 |
| 50-60 | 7077 | 92.89% | 0.00% | 18.02% | 27,453,418.06 |
| 60-75 | 2849 | 93.68% | 0.00% | 7.32% | 11,482,805.06 |

### Banda de revision manual

#### employment_type
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| full_time | 24857 | 94.22% | 4.07% | 64.23% | 106,584,050.35 |
| part_time | 4032 | 88.54% | 7.27% | 9.79% | 6,431,603.58 |
| retired | 2775 | 95.24% | 4.00% | 7.25% | 7,624,154.93 |
| self_employed | 5248 | 88.95% | 6.88% | 12.80% | 23,931,582.81 |
| unemployed | 3088 | 70.01% | 18.33% | 5.93% | 1,125,478.73 |

#### income_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| Q1 | 7946 | 83.15% | 10.67% | 18.12% | 8,560,290.70 |
| Q2 | 8008 | 92.99% | 4.60% | 20.42% | 21,879,412.80 |
| Q3 | 8081 | 93.94% | 4.33% | 20.82% | 29,653,778.27 |
| Q4 | 8095 | 93.63% | 4.73% | 20.79% | 35,127,734.06 |
| Q5 | 7870 | 91.98% | 4.99% | 19.85% | 50,475,654.57 |

#### age_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| 18-30 | 6875 | 88.12% | 7.05% | 16.61% | 22,598,218.05 |
| 30-40 | 11337 | 90.45% | 6.27% | 28.12% | 39,726,425.86 |
| 40-50 | 11862 | 91.86% | 5.88% | 29.88% | 43,859,567.77 |
| 50-60 | 7077 | 93.02% | 4.72% | 18.05% | 27,864,037.61 |
| 60-75 | 2849 | 93.79% | 4.04% | 7.33% | 11,648,621.12 |

### Umbral t* + precio por riesgo

#### employment_type
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| full_time | 24857 | 94.13% | 0.00% | 64.13% | 145,257,343.27 |
| part_time | 4032 | 88.72% | 0.00% | 9.80% | 10,549,684.00 |
| retired | 2775 | 95.57% | 0.00% | 7.27% | 10,129,879.47 |
| self_employed | 5248 | 89.42% | 0.00% | 12.86% | 36,717,252.57 |
| unemployed | 3088 | 70.17% | 0.00% | 5.94% | 2,299,251.81 |

#### income_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| Q1 | 7946 | 83.19% | 0.00% | 18.12% | 13,249,851.84 |
| Q2 | 8008 | 93.14% | 0.00% | 20.44% | 30,573,597.08 |
| Q3 | 8081 | 93.95% | 0.00% | 20.81% | 41,063,595.91 |
| Q4 | 8095 | 93.64% | 0.00% | 20.78% | 49,471,471.90 |
| Q5 | 7870 | 92.06% | 0.00% | 19.86% | 70,594,894.39 |

#### age_band
| Segmento | N | Aprobacion | Revision | Participacion aprobados | Ganancia |
|---|---:|---:|---:|---:|---:|
| 18-30 | 6875 | 88.25% | 0.00% | 16.63% | 34,631,606.18 |
| 30-40 | 11337 | 90.57% | 0.00% | 28.14% | 57,585,543.31 |
| 40-50 | 11862 | 91.96% | 0.00% | 29.90% | 60,756,514.02 |
| 50-60 | 7077 | 92.89% | 0.00% | 18.02% | 37,044,740.98 |
| 60-75 | 2849 | 93.68% | 0.00% | 7.32% | 14,935,006.62 |

## Limitaciones declaradas

- Modelo economico simplificado v1: interes simple por plazo completo, sin amortizacion mensual, sin descuento de flujos, sin prepago ni pagos parciales, y sin costo de fondeo separado.
- La probabilidad de default del modelo se mantiene fija si se activa precio por riesgo (sin retroalimentacion tasa -> PD).
- La revision manual usa sensibilidad y especificidad supuestas y editables, con muestreo reproducible por semilla; no representa desempeno real de revisores.
- Los valores economicos por defecto son ilustrativos y editables; no representan valores de mercado.
- Los datos son sinteticos y el scoring no es apto para decisiones crediticias reales (S6).
- El barrido de umbral se hizo solo en calibracion; las politicas de test se definieron antes de evaluar test.
