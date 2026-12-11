# BMV & SIC Execution Friction, Null-Calibration & Risk Audit (`reto-quant-v2`)

[![CI](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/islazybro/bmv-sic-execution-ml-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **English Summary:** Reproducible quantitative risk and ML validation framework for Mexican equities (**BMV Local** and **SIC MXN**), developed after placing Top 1% (#13 / 1,421) in the Reto Actinver 2026 university trading contest. It quantifies real order-book spreads and missing-side execution risk (`n = 107` two-sided quotes, Nov 7–13, 2026), calibrates block-permutation null tests and minimum detectable IC (`MDIC = +0.0576` on `809 × 195` sessions, 2022–2026), and enforces automatic model abstention when signals fail statistical or net-of-cost gates.

**Autor:** Josue Sánchez González · Ingeniería Matemática (ESFM–IPN, rama financiera)

Este proyecto responde una pregunta práctica de riesgo y ciencia de datos financieros en México: **¿qué tan reales son las señales de Machine Learning de corto plazo una vez que se descuentan la iliquidez real del libro, la falta de contraparte y el riesgo de falsos positivos?**

> **Principio rector:** ningún modelo se promueve por un buen resultado en cuaderno. Si no supera la calibración bajo hipótesis nula, la potencia mínima detectable (`MDIC`) y los costos reales de ejecución, el sistema **se abstiene automáticamente**.

---

## Tres hallazgos concretos (evidencia sellada a $0 USD)

### 1. Liquidez real: el SIC cuesta ~15× más que BMV Local y carece de punta 1 de cada 4 veces
Sobre **`n = 134` lecturas reales de libro (`n = 107` bilaterales válidas, `07–13 nov 2026`)**:
- **BMV Local (`n = 59` lecturas, `52` bilaterales):** spread mediano **`10.88 bps`** (`p75 = 39.79`, `p90 = 56.54`) y punta ausente (`MISSING_SIDE_NO_FILL`) en **`11.86%`** (`7/59`, IC Wilson 95% `[5.9%, 22.5%]`).
- **SIC MXN (`n = 75` lecturas, `55` bilaterales):** spread mediano **`158.67 bps`** (`p75 = 374.40`, `p90 = 450.69`) y punta ausente en **`26.67%`** (`20/75`, IC Wilson 95% `[18.0%, 37.6%]`).
- **Comisiones reales (`n = 202` fills conciliados, `06 oct – 06 nov 2026`):** **`11.60 bps`** por lado (`~23.2 bps` round-trip con IVA).
- **Estado del holdout prospectivo (`v1.2`):** los ciclos prospectivos posteriores (`v1.1` y `v1.2`) se cerraron formalmente como incompletos (`CLOSED_INCOMPLETE_PROVIDER_ACCESS_EXPIRED` el `11 dic 2026` al expirar la cuenta demo del torneo en SiBolsa), sin filas vacías ni *peeking*; por ello, la mejora de MAE de Ridge en Local (`15.36` vs. `24.56 bps`, `1` día OOS) permanece estrictamente como **`EXPLORATORY`**.

![Evidencia empírica de fricción y liquidez BMV Local vs. SIC](figures/01_friccion_spreads_y_censura.png)

### 2. Calibración nula (`B = 200`): `Ridge + Huber` controla colas donde `OLS` falla al `20%`, y el `MDIC` frena afirmaciones de alfa
Sobre un panel causal de **`809` sesiones × `195` emisoras (`15 nov 2022 – 11 nov 2026`)**, con **`51` orígenes OOS no solapados de 5 días** (mínimo `504` sesiones de entrenamiento, embargo de `20` sesiones y permutaciones por bloques de 5 días):
- **Control de falsos positivos (`α = 5%`, banda pre-registrada `[2%, 9%]`):** `Ridge + pérdida robusta Huber` calibró limpiamente (`Clark-West 7.0%`, `Fama-MacBeth 4.5%`, `Spearman t` 2 colas `5.0%`), mientras que `Ridge OLS` sin pérdida robusta infló falsos positivos a **`20.0%`** (`40/200`) en Clark-West por colas extremas.
- **Potencia mínima detectable (`MDIC`, 80% potencia, `α = 5%`):** **`+0.0576`** de IC Spearman (verificado con inyección de señal `IC = 0.1036`, `100%` detección). El IC observado real (`-0.00715`, `t = -0.261`) cae por debajo del umbral detectable ⇒ el sistema **rechaza declarar alfa** con 4 años de historia.

![Bloque E: calibración nula por bloques y MDIC](figures/02_prueba_nula_ml_y_mdic.png)

### 3. Verificación del mecanismo de costos (datos sintéticos, no resultado de mercado) y orden de magnitud económico
- **Verificación mecánica (`12` ventanas sintéticas comunes, `16` escenarios `piso/p50/p75/p90`):** con exposición congelada, el orden relativo de estrategias se conservó `16/16`. Esto verifica la coherencia mecánica de costos proporcionales en el simulador — **no** constituye un resultado empírico de mercado.
- **Cálculo de orden de magnitud (economía de rotación semanal):** incluso si una historia más larga permitiera detectar un `IC ≈ 0.03` real, con dispersión semanal `σ_5d ≈ 3.5%` y selección del quintil superior (`z ≈ 1.4`) el alfa bruto sería del orden de **`~15 bps/semana`**, insuficiente frente a **`~34 bps`** de round-trip en Local (`~23 bps` comisión+IVA + `~11 bps` spread) y completamente inviable frente a **`~180+ bps`** en SIC.
- **Conexión con gestión de colas (CVaR):** tanto en modelos predictivos (Huber vs. OLS) como en ejecución (spreads extremos y puntas ausentes), el riesgo decisivo vive en las colas.

![Verificación mecánica de sensibilidad a costos en 16 escenarios sintéticos](figures/03_sensibilidad_costos_16_escenarios.png)

---

## Estudios de caso (Riesgos de mercado y control operativo)

- **[Caso 1 · `FIBRAMQ 12` y el falso disparo de stop intradía](case_studies/01_fibramq12_stop_intradia.md)** *(lección de proceso)*: caída intradía de `-13.11%` (`$38.23`) el `06 nov 2026` tras OPA (`98.12%` de aceptación) frente a cierre en `$44.00`; impacto contrafactual de `~$10,483 MXN` (~`105 bps` de NAV) y los dos controles nacidos (stops solo al cierre + filtro de eventos corporativos binarios).
- **[Caso 2 · Backtest VaR/CVaR de cartera fija de 14 emisoras](case_studies/02_backtest_var_cvar.md)** *(diagnóstico de riesgo de mercado, `n = 559` días OOS `feb 2024 – nov 2026`)*: comparación causal de Simulación Histórica (`250d`) vs. EWMA Normal (`λ = 0.94`) al `95%` y `99%` con pruebas de **Kupiec**, **Christoffersen**, **semáforo de Basilea** (`VERDE` en los últimos `250d`) y severidad de colas **ES/VaR** (`+20%` a `+22%` de subestimación en excepciones al 99%, más advertencia de baja potencia en ventanas de 250 días).

---

## Reproducción en un solo comando

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"

# Verifica las 3 cifras ancla, fórmula MDIC y replay sintético de 16 escenarios
.\.venv\Scripts\python.exe -B scripts\reproduce_showcase.py

# Corre la suite completa de pruebas automatizadas
.\.venv\Scripts\python.exe -B -m pytest -q
```

*(Añade `--rebuild-figures` con `matplotlib` instalado para regenerar las gráficas en `figures/`.)*

---

## Transparencia, arquitectura y privacidad

- **Estructura limpia:** `src/reto_quant_v2/` contiene únicamente el núcleo activo de fricción, validación nula, riesgos, backtest sintético y auditoría de profundidad. Prototipos experimentales descartados (`rivals_posterior.py`, `shadow.py`) se retiraron de `main` y quedaron preservados en el tag `archive/v1-tournament-prototypes`.
- **Uso transparente de asistentes de IA:** parte de la infraestructura de código, pruebas y documentación fue co-escrita y refactorizada con apoyo de asistentes de IA. La metodología estadística, los criterios de pre-registro, el análisis de riesgo y la verificación matemática de los resultados principales son autoría y responsabilidad mía; en [docs/GUIA_PIZARRON_Y_RECALCULO.md](docs/GUIA_PIZARRON_Y_RECALCULO.md) documento las derivaciones y el recálculo independiente de cada cifra ancla.
- **Privacidad y licencias:** este repositorio **no** incluye datos crudos propietarios del concurso (`market_data_raw.csv`), capturas crudas de SiBolsa, alias de otros participantes ni cachés/archivos de proveedores comerciales (Yahoo/EODHD). Detalle completo de límites en [LIMITACIONES.md](LIMITACIONES.md).
- **Aviso de no afiliación:** proyecto académico e independiente sin fines comerciales, no afiliado, patrocinado ni respaldado por Grupo Financiero Actinver, la Bolsa Mexicana de Valores (BMV) ni terceros; no copia ni redistribuye contenido del portal del Reto.
