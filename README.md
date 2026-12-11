# Auditoría de riesgo de mercado (VaR/CVaR), fricción de ejecución y validación nula (BMV y SIC)

[![CI](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **English Summary:** Reproducible market-risk backtesting and execution-friction audit for Mexican equities (**BMV Local** and **SIC MXN**), built after placing #13 / 1,421 in the Reto Actinver 2026 university trading contest. It evaluates causal Historical (250d) and EWMA (`λ = 0.94`) **VaR/CVaR** over `n = 559` out-of-sample days (Feb 2024–Nov 2026), measures live order-book spreads and missing-side execution risk (`n = 107` two-sided quotes, Nov 7–13, 2026), and runs block-permutation null calibration (`B = 200`, `MDIC = +0.0576` across `809 × 195` sessions).

**Autor:** Josue Sánchez González · Ingeniería Matemática (ESFM–IPN, rama financiera)

Este repositorio documenta tres análisis empíricos de riesgo de mercado, microestructura y validación estadística sobre renta variable listada en México (**BMV Local** y **SIC**):
1. Qué tan bien capturan las colas reales dos modelos estándar de **VaR y Expected Shortfall (CVaR)** fuera de muestra.
2. Cuánto cuesta operar cuando se miden **spreads reales y ausencia de contraparte** en el libro de posturas.
3. Cómo calibrar **falsos positivos y potencia mínima detectable (`MDIC`)** antes de aceptar cualquier señal cuantitativa.

---

## Hallazgos principales

### 1. Backtest VaR/CVaR (`n = 559` días OOS, `feb 2024 – nov 2026`): subcobertura al `99%` y colas más pesadas que el ES pronosticado
Sobre una cartera hipotética fija de **14 emisoras** con historial común completo (`pesos constantes` con rebalanceo diario implícito, sin caja y con sesgo de supervivencia explícito; detalle completo en [case_studies/02_backtest_var_cvar.md](case_studies/02_backtest_var_cvar.md)):
- **Cobertura `95%` vs. `99%`:** al `95%` las excepciones son ligeramente conservadoras (`24` en Histórico 250d y `21` en EWMA `λ = 0.94`, frente a `27.95` esperadas), mientras que al `99%` ambos modelos presentan subcobertura (`10` y `8` rupturas frente a `5.59` esperadas).
- **Severidad de colas (`ES / VaR`):** en ambos niveles, cuando el VaR se rompe, la pérdida media realizada supera al Expected Shortfall pronosticado entre **`+11.4%` y `+14.0%` al `95%`** (`n = 24` y `n = 21` excepciones) y, como orden de magnitud, entre **`≈ +20%` y `+22%` al `99%`** (`n = 10` en Histórico, `1.52×` vs. `1.27×` VaR; `n = 8` en EWMA Normal, `1.40×` vs. `1.15×` VaR).
- **Semáforo móvil estilo Basilea (`310` ventanas traslapadas de `250d` al `99%`):** aunque el último corte cierra en VERDE (`2` y `3` excepciones), la trayectoria móvil alcanzó picos de **`8` excepciones** en Histórico (`138/310` ventanas traslapadas en AMARILLO) y **`6`** en EWMA (`162/310` en AMARILLO) tras el episodio de abril 2025 (`03, 07 y 10 abr`), donde EWMA ilustró el balance entre rápida reactividad (`VaR 99%` en `5.18%` el `10 abr`) y prociclicidad.
- **Potencia estadística:** ningún `p`-valor de Kupiec o Christoffersen rechaza al `5%`; con esta potencia (en `250` días al `99%` solo se esperan `2.5` rupturas), eso **no** demuestra que el modelo sea adecuado.

![Caso 2: Backtest VaR/CVaR y semáforo móvil estilo Basilea](figures/04_backtest_var_cvar.png)

---

### 2. Liquidez de ejecución: el SIC cuesta `≈ 15×` más que BMV Local y carece de punta 1 de cada 4 veces
Sobre **`n = 134` lecturas reales de libro (`n = 107` bilaterales válidas, `07–13 nov 2026`)**:
- **BMV Local (`n = 59` lecturas, `52` bilaterales):** spread mediano **`10.88 bps`** (`p75 = 39.79`, `p90 = 56.54`) y punta ausente en **`11.86%`** (`7/59`, IC Wilson 95% `[5.9%, 22.5%]`).
- **SIC MXN (`n = 75` lecturas, `55` bilaterales):** spread mediano **`158.67 bps`** (`p75 = 374.40`, `p90 = 450.69`) y punta ausente en **`26.67%`** (`20/75`, IC Wilson 95% `[18.0%, 37.6%]`).
- **Comisiones observadas (`n = 202` ejecuciones conciliadas, `06 oct – 06 nov 2026`):** **`11.60 bps`** por lado (`≈ 23.2 bps` ida y vuelta con IVA).
- **Holdout prospectivo (`v1.2`):** los ciclos prospectivos posteriores (`v1.1` y `v1.2`) se cerraron formalmente como incompletos (`CLOSED_INCOMPLETE_PROVIDER_ACCESS_EXPIRED` el `11 dic 2026` al expirar la cuenta demo en SiBolsa), sin filas vacías ni ajuste posterior; la mejora de MAE de Ridge en Local (`15.36` vs. `24.56 bps`, `1` día OOS) permanece marcada como **`EXPLORATORY`**.

![Evidencia empírica de fricción y liquidez BMV Local vs. SIC](figures/01_friccion_spreads_y_censura.png)

---

### 3. Calibración nula por bloques (`B = 200`): `Ridge + Huber` controla falsos positivos donde `OLS` falla al `20%`
Sobre un panel causal de **`809` sesiones × `195` emisoras (`15 nov 2022 – 11 nov 2026`)**, con **`51` orígenes OOS no solapados de 5 días** (mínimo `504` sesiones de entrenamiento, embargo de `20` sesiones y permutaciones por bloques de 5 días):
- **Control de error tipo I (`α = 5%`, banda pre-registrada `[2%, 9%]`):** `Ridge + Huber` calibró en las 4 pruebas (`Clark-West 7.0%`, `Fama-MacBeth 4.5%`, `Spearman t` bilateral `5.0%`, unilateral `2.5%`), mientras que `Ridge OLS` subió a **`20.0%`** (`40/200`) en Clark-West por sensibilidad a colas extremas.
- **Potencia mínima detectable (`MDIC`, `80%` potencia, `α = 5%`):** **`+0.0576`** de IC Spearman (verificado con señal inyectada `IC = +0.1036`, `100%` de detección). El IC observado real (`-0.00715`) queda debajo del umbral detectable, por lo que el sistema se abstiene automáticamente.

![Bloque E: calibración nula por bloques y MDIC](figures/02_prueba_nula_ml_y_mdic.png)

---

### 4. Verificación mecánica de costos (`4 × 4` sintético) y control operativo post-mortem (`FIBRAMQ 12`)
- **Malla sintética de costos (`12` ventanas comunes, `16` combinaciones `piso/p50/p75/p90`):** verifica la coherencia mecánica de costos proporcionales en el simulador (no es un resultado de mercado). Como orden de magnitud para rotación semanal, incluso un `IC ≈ 0.03` con `σ_5d ≈ 3.5%` y selección del quintil superior (`z ≈ 1.4`) daría `≈ 15 bps/semana` brutos, insuficientes frente a `≈ 34 bps` ida y vuelta en Local o `≈ 180+ bps` en SIC.
- **[Caso 1 · `FIBRAMQ 12` y el falso disparo de stop intradía](case_studies/01_fibramq12_stop_intradia.md)** *(lección de proceso, `n = 1` evento del `06 nov 2026`)*: tras una OPA con `98.12%` de aceptación a `$44.00 MXN`, el mínimo intradía de mercado tocó `$38.30` (`-12.95%`) y cerró ese mismo día en `$44.00`. Un stop intradía habría cristalizado `$10,277.10 MXN` brutos (`$10,357.20 MXN` netos con comisión, `≈ 104 bps` sobre `$1,000,000`) de pérdida frente al cierre; documenta los controles operativos adoptados (stops al cierre y filtro de eventos binarios) y su riesgo simétrico no medible sin datos tick a tick.

![Verificación mecánica de sensibilidad a costos en malla 4x4](figures/03_sensibilidad_costos_16_escenarios.png)

---

## Reproducción

**Qué reproduce este comando y qué no:** `scripts/reproduce_showcase.py` verifica matemáticamente las cifras agregadas selladas en `artifacts/` (fricción, calibración nula, `MDIC`, costos y resumen VaR/CVaR) y ejecuta en vivo las suites de backtest sintético y VaR/CVaR sobre series generadas localmente. Los datos crudos propietarios del concurso y del proveedor **no** se publican por restricciones de licencia.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"

python -B scripts/reproduce_showcase.py
python -B -m pytest -q
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"

.\.venv\Scripts\python.exe -B scripts\reproduce_showcase.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

*(Con `matplotlib` instalado, añadir `--rebuild-figures` a `scripts/reproduce_showcase.py` regenera las gráficas 1 a 3 en `figures/`.)*

---

## Arquitectura, transparencia y privacidad

- **Estructura limpia:** `src/reto_quant_v2/` mantiene solo el núcleo activo de riesgo de mercado (`var_backtest.py`), fricción, validación nula, backtest sintético y auditoría de profundidad. Prototipos descartados (`rivals_posterior.py`, `shadow.py`) se retiraron de `main` y quedaron archivados en el tag `archive/v1-tournament-prototypes`.
- **Uso de asistentes de IA:** parte de la infraestructura de código, pruebas y documentación se apoyó en asistentes de IA. La metodología estadística, los criterios de pre-registro, el análisis de riesgo y la verificación matemática de las cifras principales son responsabilidad mía; en [docs/GUIA_PIZARRON_Y_RECALCULO.md](docs/GUIA_PIZARRON_Y_RECALCULO.md) están las derivaciones y fórmulas para recalcular cada cifra desde cero.
- **Privacidad y licencias:** este repositorio **no** incluye datos crudos propietarios del concurso (`market_data_raw.csv`), capturas crudas de SiBolsa, alias de otros participantes ni cachés o archivos de proveedores comerciales (Yahoo/EODHD). Detalle completo de alcances en [LIMITACIONES.md](LIMITACIONES.md).
- **Aviso de no afiliación:** proyecto académico e independiente sin fines comerciales, no afiliado, patrocinado ni respaldado por Grupo Financiero Actinver, la Bolsa Mexicana de Valores (BMV) ni terceros; no copia ni redistribuye contenido del portal del Reto.
