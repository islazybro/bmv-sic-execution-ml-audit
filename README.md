# Auditoría de fricción de ejecución, calibración nula y riesgo de mercado (BMV y SIC)

[![CI](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **English Summary:** Reproducible market-risk and ML validation framework for Mexican equities (**BMV Local** and **SIC MXN**), built after finishing #13 / 1,421 in the Reto Actinver 2026 university trading contest. It measures live order-book spreads and missing-side execution risk (`n = 107` two-sided quotes, Nov 7–13, 2026), runs block-permutation null calibration with minimum detectable IC (`MDIC = +0.0576` on `809 × 195` sessions, 2022–2026), backtests Historical and EWMA VaR/CVaR (`n = 559` OOS days, Feb 2024–Nov 2026), and enforces automatic model abstention when statistical or cost gates fail.

**Autor:** Josue Sánchez González · Ingeniería Matemática (ESFM–IPN, rama financiera)

Este repositorio analiza dos problemas prácticos de riesgo y modelación cuantitativa en renta variable mexicana: cuánto cuesta realmente operar en **BMV Local** frente al **SIC** cuando se miden spreads y falta de contraparte en el libro, y si una señal de Machine Learning de corto plazo sobrevive a pruebas estrictas bajo hipótesis nula y a los costos de ejecución.

Ningún modelo se aprueba por ajuste en muestra: si falla la calibración nula, queda por debajo de la potencia mínima detectable (`MDIC`) o no cubre costos reales, el sistema se abstiene.

---

## Estudios de caso (riesgo de mercado y control operativo)

- **[Caso 2 · Backtest VaR/CVaR de cartera hipotética fija de 14 emisoras](case_studies/02_backtest_var_cvar.md)** (`n = 559` días OOS, `13 feb 2024 – 11 nov 2026`, pesos constantes sin caja):
  - **Severidad de colas (`ES / VaR`):** como orden de magnitud al `99%`, la pérdida realizada en días de excepción superó al Expected Shortfall pronosticado en **`≈ +22%`** con EWMA Normal (`n = 8` excepciones, `1.40×` vs. `1.15×`) y en **`≈ +20%`** con Simulación Histórica (`n = 10` excepciones, `1.52×` vs. `1.27×`); la dirección se mantiene al `95%` con mayor soporte muestral (`+14.0%` con `n = 21` en EWMA y `+11.4%` con `n = 24` en Histórico).
  - **Semáforo móvil estilo Basilea (`310` ventanas traslapadas de `250d` al 99%, cartera hipotética):** aunque ambos cierran en VERDE en los últimos `250d` (`2` y `3` excepciones), alcanzaron picos de **`8` excepciones** (Histórico, `138/310` ventanas traslapadas en AMARILLO) y **`6` excepciones** (EWMA, `162/310` en AMARILLO), reflejando la persistencia en ventana del episodio de abril 2025 (donde EWMA reaccionó subiendo el VaR 99% a `5.18%` el `10 abr`, ilustrando el balance entre reactividad y prociclicidad).
  - **Potencia estadística:** ningún `p`-valor de Kupiec o Christoffersen rechaza al `5%`; con esta potencia (especialmente al `99%`), eso **no** demuestra que el modelo sea adecuado.
- **[Caso 1 · `FIBRAMQ 12` y el falso disparo de stop intradía](case_studies/01_fibramq12_stop_intradia.md)** *(lección de proceso, `n = 1` evento real el `06 nov 2026`)*: tras una OPA con `98.12%` de aceptación a `$44.00 MXN`, el mínimo intradía de mercado tocó `$38.30` (`-12.95%`) antes de cerrar el mismo día en `$44.00`. Un stop intradía automático habría generado una pérdida innecesaria frente al cierre de `$10,277.10 MXN` brutos (`$10,357.20 MXN` netos con comisión+IVA de `11.60 bps`, `≈ 104 bps` sobre el capital inicial de `$1,000,000`). Se documentan los dos controles operativos adoptados (stops al cierre y filtro de eventos binarios) junto con su contraparte de riesgo no medible sin datos tick a tick.

---

## Tres hallazgos empíricos de ejecución y validación ML (`$0 USD`)

### 1. Liquidez real: el SIC cuesta ≈ 15× más que BMV Local y carece de punta 1 de cada 4 veces
Sobre **`n = 134` lecturas reales de libro (`n = 107` bilaterales válidas, `07–13 nov 2026`)**:
- **BMV Local (`n = 59` lecturas, `52` bilaterales):** spread mediano **`10.88 bps`** (`p75 = 39.79`, `p90 = 56.54`) y punta ausente (`MISSING_SIDE_NO_FILL`) en **`11.86%`** (`7/59`, IC Wilson 95% `[5.9%, 22.5%]`).
- **SIC MXN (`n = 75` lecturas, `55` bilaterales):** spread mediano **`158.67 bps`** (`p75 = 374.40`, `p90 = 450.69`) y punta ausente en **`26.67%`** (`20/75`, IC Wilson 95% `[18.0%, 37.6%]`).
- **Comisiones reales (`n = 202` ejecuciones conciliadas, `06 oct – 06 nov 2026`):** **`11.60 bps`** por lado (`≈ 23.2 bps` ida y vuelta con IVA).
- **Cierre del holdout prospectivo (`v1.2`):** los ciclos prospectivos posteriores (`v1.1` y `v1.2`) se cerraron como incompletos (`CLOSED_INCOMPLETE_PROVIDER_ACCESS_EXPIRED` el `11 dic 2026` al expirar la cuenta demo en SiBolsa), sin filas vacías ni ajuste posterior; por ello, la mejora de MAE de Ridge en Local (`15.36` vs. `24.56 bps`, `1` día OOS) permanece marcada como **`EXPLORATORY`**.

![Evidencia empírica de fricción y liquidez BMV Local vs. SIC](figures/01_friccion_spreads_y_censura.png)

### 2. Calibración nula (`B = 200`): `Ridge + Huber` controla falsos positivos donde `OLS` falla al `20%`
Sobre un panel causal de **`809` sesiones × `195` emisoras (`15 nov 2022 – 11 nov 2026`)**, con **`51` orígenes OOS no solapados de 5 días** (mínimo `504` sesiones de entrenamiento, embargo de `20` sesiones y permutaciones por bloques de 5 días):
- **Control de falsos positivos (`α = 5%`, banda pre-registrada `[2%, 9%]`):** `Ridge + Huber` calibró dentro de banda (`Clark-West 7.0%`, `Fama-MacBeth 4.5%`, `Spearman t` bilateral `5.0%`), mientras que `Ridge OLS` elevó falsos positivos a **`20.0%`** (`40/200`) en Clark-West por sensibilidad a colas extremas.
- **Potencia mínima detectable (`MDIC`, `80%` potencia, `α = 5%`):** **`+0.0576`** de IC Spearman (verificado con inyección de señal `IC = 0.1036`, `100%` de detección). El IC observado real (`-0.00715`, `t = -0.261`) cae por debajo del umbral detectable, por lo que no se declara alfa con 4 años de historia.

![Bloque E: calibración nula por bloques y MDIC](figures/02_prueba_nula_ml_y_mdic.png)

### 3. Verificación del mecanismo de costos (datos sintéticos) y orden de magnitud económico
- **Verificación mecánica (`12` ventanas sintéticas comunes, `16` escenarios `piso/p50/p75/p90`):** con exposición congelada, el orden relativo de estrategias se conservó `16/16`. Esto verifica únicamente la coherencia mecánica de costos proporcionales en el simulador; **no** es un resultado de mercado.
- **Orden de magnitud económico (rotación semanal):** incluso con un `IC ≈ 0.03` real, una dispersión semanal `σ_5d ≈ 3.5%` y selección del quintil superior (`z ≈ 1.4`), el retorno bruto esperado rondaría **`15 bps/semana`**, por debajo de **`≈ 34 bps`** de costo ida y vuelta en Local (`23.2 bps` comisión+IVA + `10.9 bps` spread mediano) y muy por debajo de **`≈ 180+ bps`** en SIC.

![Verificación mecánica de sensibilidad a costos en 16 escenarios sintéticos](figures/03_sensibilidad_costos_16_escenarios.png)

---

## Reproducción

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"

# Verifica las cifras selladas, fórmula MDIC, replay sintético de costos y resumen VaR/CVaR
.\.venv\Scripts\python.exe -B scripts\reproduce_showcase.py

# Ejecuta la suite de pruebas automatizadas
.\.venv\Scripts\python.exe -B -m pytest -q
```

*(Con `matplotlib` instalado, `python -B scripts\reproduce_showcase.py --rebuild-figures` regenera las gráficas 1 a 3 en `figures/`.)*

---

## Arquitectura, transparencia y privacidad

- **Estructura limpia:** `src/reto_quant_v2/` mantiene solo el núcleo activo de fricción, validación nula, riesgos (`var_backtest.py`), backtest sintético y auditoría de profundidad. Los prototipos experimentales descartados (`rivals_posterior.py`, `shadow.py`) se retiraron de `main` y quedaron archivados en el tag `archive/v1-tournament-prototypes`.
- **Uso de asistentes de IA:** parte de la infraestructura de código, pruebas y documentación se apoyó en asistentes de IA. La metodología estadística, los criterios de pre-registro, el análisis de riesgo y la verificación matemática de las cifras principales son responsabilidad mía; en [docs/GUIA_PIZARRON_Y_RECALCULO.md](docs/GUIA_PIZARRON_Y_RECALCULO.md) están documentadas las derivaciones y el recálculo independiente.
- **Privacidad y licencias:** este repositorio **no** incluye datos crudos propietarios del concurso (`market_data_raw.csv`), capturas crudas de SiBolsa, alias de otros participantes ni cachés o archivos de proveedores comerciales (Yahoo/EODHD). Detalle completo en [LIMITACIONES.md](LIMITACIONES.md).
- **Aviso de no afiliación:** proyecto académico e independiente sin fines comerciales, no afiliado, patrocinado ni respaldado por Grupo Financiero Actinver, la Bolsa Mexicana de Valores (BMV) ni terceros; no copia ni redistribuye contenido del portal del Reto.
