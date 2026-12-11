# Fricción y ejecución · evidencia archivada

## Limitaciones

Toda la evidencia de fricción describe únicamente la semana de cierre del certamen (07–13 nov) con tamaños de orden de cuenta única del concurso. 2026-11-13 quedó consumido como holdout. Cualquier ajuste futuro requiere capturar días nuevos.

- **EXPLORATORY**. Un solo día de prueba comparte un choque de mercado entre emisoras. El bootstrap histórico por ticker no mide variación entre fechas.
- **INSUFFICIENT_DATA**. El soporte diario de entrenamiento impide publicar intervalos por clase.
- **POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND**. La cobertura fuera de banda permite publicar únicamente el punto de esa clase.
- **OHLC_PROXY_REJECTED**. Los proxies OHLC rechazados carecen de uso para imputar el spread.
- **DIAGNOSTIC_ONLY_NO_ALPHA_CLAIM**. El panel sin permutar solo aporta un diagnóstico frente a la potencia de la prueba.
- **NON_IDENTIFIABLE_FROM_SINGLE_EDITION_AND_TOP_ONLY_RANKS**. Una edición con puestos parciales no identifica la mezcla poblacional de rivales.

## A. Cobertura fuera de muestra

| Clase | Nivel | Train / test | Días OOS | Emisoras OOS | Estado V1 | Lectura | MAE modelo / mediana (bps) | Cobertura |
|---|---|---:|---:|---:|---|---|---:|---|
| Local | day | 19 / 9 | 1 | 9 | INSUFFICIENT_DATA | INSUFFICIENT_DATA | N/D | N/D |
| SIC | day | 20 / 13 | 1 | 13 | INSUFFICIENT_DATA | INSUFFICIENT_DATA | N/D | N/D |
| Local | session | 34 / 18 | 1 | 9 | PASS_MODEL_WITH_INTERVAL | EXPLORATORY (test_days < 5) | 15.36 / 24.56 | 13/18 = 72.22%, IC Wilson 95% [49.1%, 87.5%] |
| SIC | session | 33 / 22 | 1 | 13 | POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND | POINT_ONLY_INTERVAL_COVERAGE_OUT_OF_BAND | 139.94 / 146.43 | 15/22 = 68.18%, IC Wilson 95% [47.3%, 83.6%] |

Wilson describe la proporción de aciertos. La dependencia entre cotizaciones limita su interpretación temporal.

## B. Censura y spreads

Hay 134 lecturas, de las cuales 107 tienen dos lados.

| Clase | Spread condicional a cotización bilateral, p50 / p75 / p90 (bps) | Probabilidad de lado faltante (MISSING_SIDE_NO_FILL) |
|---|---:|---|
| Local | 10.88 / 39.79 / 56.54 | 7/59 = 11.86%, IC Wilson 95% [5.9%, 22.5%] |
| SIC | 158.67 / 374.40 / 450.69 | 20/75 = 26.67%, IC Wilson 95% [18.0%, 37.6%] |

Los percentiles bilaterales son referencias conservadoras hacia abajo por censura. Las horas más ilíquidas pueden carecer de ambas puntas. El spread incondicional no está identificado.

## C. Estimadores OHLC

SIC|MXN Abdi–Ranaldo, **NO adoptado**. En el filtro estricto, ρ = 0.5385, n = 15, p nominal = 0.0383. El IC de Fisher aproximado [0.036, 0.824] es amplio. La subestimación mediana fue 34.6 bps. Es una de 12 combinaciones del filtro estricto (24 entre filtros). Queda como hipótesis para un re-test pre-registrado con capturas nuevas y ajuste de Holm.

## D. Ejecuciones

Se conciliaron 202/202 fills. 190/202 corresponden al 2026-10-06. La desviación mediana con signo frente al cierre diario fue 61.94 bps. Describe exclusivamente el orden de magnitud. En el SIC mezcla hueco de apertura, movimiento de EE. UU. y FX nocturno. El soporte efectivo dominante equivale aproximadamente a un choque de mercado. Esta desviación queda excluida de los insumos de costos. La comisión con IVA registrada fue de 962.07 MXN (11.6031 bps sobre el nominal).

## E. Potencia y rivales

Con la potencia pre-registrada, **con esta muestra no se puede detectar un IC de Spearman menor a ~0.058** (MDIC = 0.0576). El IC observado sin permutar fue -0.00715. El PPC usó N = 1,421.

| Prueba nula de ridge robusto | Rechazos / permutaciones | Tasa |
|---|---:|---:|
| clark_west_one_sided_z_crit | 14 / 200 | 7.0% |
| fama_macbeth_two_sided_z_crit | 9 / 200 | 4.5% |
| huber_delta_better_than_zero_one_sided | 0 / 200 | 0.0% |
| spearman_t_one_sided_t_crit | 5 / 200 | 2.5% |
| spearman_t_two_sided_t_crit | 10 / 200 | 5.0% |

Mezclas compatibles con los puestos publicados bajo el PPC según el archivo sellado · defensive_heavy, balanced_heavy.
