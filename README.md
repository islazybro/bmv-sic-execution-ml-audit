# BMV & SIC Execution Friction, Null-Calibration & Risk Audit (`reto-quant-v2`)

**Autor:** Josue Sánchez González · Ingeniería Matemática (ESFM–IPN, rama financiera)  
**Contexto:** Continuación reproducible y auditable tras finalizar en el **Top 1% nacional (#13 de 1,421)** del Reto Actinver Universitario 2026.

Este proyecto responde una pregunta práctica de riesgo y ciencia de datos financieros en México (**BMV Local** y **SIC MXN**): **¿qué tan reales son las señales de Machine Learning de corto plazo una vez que se descuentan la iliquidez real, la falta de contraparte y el riesgo de falsos positivos?**

> **Principio rector:** ningún modelo se promueve por un buen resultado en cuaderno. Si no supera la calibración bajo hipótesis nula, la potencia mínima detectable (`MDIC`) y los costos reales de ejecución, el sistema **se abstiene automáticamente**.

---

## Tres hallazgos concretos (evidencia sellada a $0 USD)

### 1. Liquidez real: el SIC cuesta ~15× más que BMV Local y falla sin contraparte 1 de cada 4 veces
Sobre `134` lecturas reales de libro (`107` bilaterales válidas, `07–13 nov 2026`):
- **BMV Local:** spread mediano **`10.88 bps`** (`p75 = 39.79`, `p90 = 56.54`) y punta ausente (`MISSING_SIDE_NO_FILL`) en **`11.86%`** (`7/59`, IC Wilson 95% `[5.9%, 22.5%]`).
- **SIC MXN:** spread mediano **`158.67 bps`** (`p75 = 374.40`, `p90 = 450.69`) y punta ausente en **`26.67%`** (`20/75`, IC Wilson 95% `[18.0%, 37.6%]`).
- **Lectura práctica:** entrar y salir en emisoras del SIC puede costar **`1.6%` a `4.5%`** solo en spread, más **`~23 bps`** round-trip de comisión+IVA (`11.60 bps` por lado verificados en `202/202` fills reales).

![Evidencia empírica de fricción y liquidez BMV Local vs. SIC](figures/01_friccion_spreads_y_censura.png)

### 2. Calibración nula (`B = 200`): `Ridge + Huber` controla colas donde `OLS` falla al `20%`, y el `MDIC` frena falsas afirmaciones de alfa
Sobre un panel causal de **`809` sesiones × `195` acciones/ETFs** (`51` orígenes OOS no solapados de 5 días, mínimo `504` sesiones de entrenamiento, embargo de `20` sesiones y permutaciones por bloques de 5 días preservando covarianza transversal):
- **Control de falsos positivos (`α = 5%`, banda pre-registrada `[2%, 9%]`):** `Ridge + pérdida robusta Huber` calibró limpiamente (`Clark-West 7.0%`, `Fama-MacBeth 4.5%`, `Spearman t` 2 colas `5.0%`), mientras que `Ridge OLS` sin pérdida robusta infló falsos positivos a **`20.0%`** en Clark-West por colas extremas y deriva.
- **Potencia mínima detectable (`MDIC` 80% potencia, `α = 5%`):** **`+0.0576`** de IC Spearman (verificado con inyección de señal `IC = 0.1036`, detección `100%`). El IC observado real (`-0.00715`) queda por debajo del umbral detectable ⇒ el sistema **rechaza declarar alfa** en 4 años de historia.

![Bloque E: calibración nula por bloques y MDIC](figures/02_prueba_nula_ml_y_mdic.png)

### 3. Sensibilidad a costos y economía real (conexión con gestión de colas / CVaR)
- En `16` escenarios de spread (`piso / p50 / p75 / p90` en Local × SIC) con exposición congelada sobre `12` ventanas sintéticas comunes, el orden relativo de desempeño neto se preservó **`16/16`**, y la estrategia de menor rotación (`defensive_15`) dominó en todos los regímenes.
- **Conclusión económica:** incluso si una historia de 8 años bajara el `MDIC` a `~0.023`, un `IC = 0.03` con dispersión semanal `σ ≈ 3.5%` genera `~15 bps/semana` brutos — por debajo del round-trip de `~34 bps` en Local y totalmente inviable frente a `~180+ bps` en SIC.
- **Puente con riesgo de colas (CVaR):** igual que en optimización con **CVaR**, el riesgo operativo real vive en las colas — tanto en retornos extremos (donde OLS falla y Huber protege) como en eventos de iliquidez del libro.

![Sensibilidad a costos de ejecución en 16 escenarios](figures/03_sensibilidad_costos_16_escenarios.png)

---

## Reproducción en un solo comando

```powershell
# 1. Instalar dependencias en entorno virtual
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"

# 2. Reproducir y verificar las 3 cifras ancla + auditoría de sensibilidad sintética
.\.venv\Scripts\python.exe -B scripts\reproduce_showcase.py

# 3. Correr la suite completa de pruebas automatizadas
.\.venv\Scripts\python.exe -B -m pytest -q
```

*(Para regenerar las 3 gráficas PNG añade `--rebuild-figures` con `matplotlib` instalado.)*

---

## Estructura del repositorio y política de datos

- `src/reto_quant_v2/`: módulos núcleo (`friction_evidence.py`, `null_and_ppc.py`, `spreads.py`, `backtest.py`, `panel.py`, `risk.py`, `optimizer.py`, `provider_depth.py`) + módulos experimentales/archivados de simulación de torneo (`rivals.py`, `rivals_posterior.py`, `shadow.py`, `friction_ml.py`).
- `artifacts/`: exclusivamente reportes agregados sellados y fixture sintético (sin datos crudos de terceros).
- `docs/`: [Pre-registro v1](docs/PREREGISTRO_FRICCION_EJECUCION_V1.md), [Pre-registro v1.1](docs/PREREGISTRO_FRICCION_EJECUCION_V1_1.md), [Reporte de fricción](docs/REPORTE_FRICCION_EJECUCION_V1.md) y [Guía de pizarrón](docs/GUIA_PIZARRON_Y_RECALCULO.md).
- `LIMITACIONES.md`: diagnóstico completo de límites muestrales, metodológicos y económicos.

**Privacidad y licencias:** este repositorio **no** incluye datos crudos propietarios del concurso (`market_data_raw.csv`), capturas crudas de portales, alias de participantes ni archivos de proveedores comerciales (como EODHD).
