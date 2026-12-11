# Preregistro · Evidencia de fricción y ejecución v1 (`FRICTION_EXECUTION_V1`)

**Fecha de sello:** 2026-11-17  
**Régimen de presupuesto:** `$0 USD` (sin licencia externa de bajas/dividendos `2018–2026`; [PROTOCOLO_PROFUNDIDAD_EODHD_2018_2026.md](PROTOCOLO_PROFUNDIDAD_EODHD_2018_2026.md) permanece congelado en espera de presupuesto o acceso institucional).  
**Regla de oro:** Este documento y su SHA-256 se sellan **antes** de inspeccionar resultados, spreads realizados, correlaciones OHLC o coberturas en la partición de prueba (`Test`). Si un criterio no pasa, se reporta su fallo explícitamente sin ajustar los umbrales a posteriori.

---

## 1. Inventario empírico de entradas (verificado sin leer métricas de prueba)

1. **Capturas de posturas bid/ask (`07–13 nov 2026`, solo lectura desde `reto-actinver-quant_2`):**
   - `11` archivos de captura (`132` filas brutas: `107` con `bid > 0`, `ask >= bid` y cantidades positivas cuando existen; `25` con lado faltante o sin sesión).
   - Las observaciones válidas de dos lados abarcan **5 días hábiles efectivos** (`2026-11-09` a `2026-11-13`).
   - En BMV tanto emisoras locales (`WALMEX *`, `AC *`, `PINFRA *`) como SIC (`AAPL *`, `MSFT *`) utilizan serie `*`. La clasificación `Local` vs. `SIC` se fija **exclusivamente por catálogo cerrado de emisora**, nunca por el carácter `*`:
     - **`Local` (13):** `AC`, `ACTDUAL B` (excluido de proxies OHLC bursátiles por ser fondo multiactivo/deuda), `CHDRAUIB`, `FEMSA UBD`, `FIBRAMQ 12`, `FUNO 11`, `GCC`, `GENTERA`, `KOF UBL`, `NAFTRAC ISHRS`, `PINFRA`, `SIGMAF A`, `WALMEX`.
     - **`SIC` (15):** `AAPL`, `ABBV`, `BRKB`, `FSLR`, `JPM`, `KO`, `MA`, `MSFT`, `ROKU`, `SOFI`, `TMO`, `TX`, `UPST`, `V`, `XOM`.
   - **Dos granularidades declaradas (desduplicación determinista):**
     - **Nivel sesión:** llave `(date, session_window ∈ {midday, close}, canonical_ticker, market_bucket)` (`~52` `Local`, `~55` `SIC`). Ante múltiples lecturas de la misma ventana y llave, se conserva la más temprana con marca válida (`captured_utc` / `read_utc`).
     - **Nivel día:** llave `(date, canonical_ticker, market_bucket)` exigida por `spreads.spread_estimator()` (que rechaza duplicados por día con `AMBIGUOUS_OBSERVED_SPREAD`). Regla fija: elegir la captura de **cierre (`close`)** y usar **`midday`** únicamente si no existió captura válida al cierre ese día (`~28` `Local`, `~33` `SIC` en 5 días).
2. **Fills reales del torneo (`movimientos_observados.json`):**
   - `202` operaciones ejecutadas en `6` fechas (`06/OCT/2026`: 190, `14/OCT/2026`: 8, `16/OCT/2026`: 1, `23/OCT/2026`: 1, `03/NOV/2026`: 1, `06/NOV/2026`: 1).
   - Al ocurrir antes de las capturas bid/ask (`07–13 nov`), **no existe midpoint simultáneo**; la referencia auditable es el **cierre oficial del RAW de Actinver en su misma fecha** (presente en los `6/6` archivos locales de octubre–noviembre) más la comisión oficial (`11.60 bps` con IVA).
3. **Barras OHLCV gratuitas para evaluar `spreads.py` (`2026-10`..`2026-11-13`):**
   - Barras archivadas en `runs/provider_probe/eod_*.json`, `daily-2026-11-11/12/13`, `kicker_ohlcv_20261105_20261113.csv` y `prices_sibolsa_close_view.csv`, complementadas de ser necesario con Yahoo Finance gratuito (`.MX` para `MXN` y primario US para `USD` con advertencia `PRIMARY_USD_WITHOUT_OBSERVED_SIC_PREMIUM` cuando no haya OHLCV SIC en MXN).
4. **Serie diaria gratuita `2022–2026` para prueba nula ML y PPC:**
   - Panel RAW `2022-09-12..2026-11-13` (~`1,040+` sesiones, `216+` emisoras) y cierre oficial `N = 1,421` en `final-official-ranking-20261117/`.

---

## 2. Partición cronológica y criterios `PASS / FAIL` fijados antes de ejecutar

La partición cronológica para posturas y calibración OHLC queda sellada antes de tocar `Test`:
- **`Train`:** `2026-11-09` a `2026-11-12` (`4` días hábiles, `67` observaciones válidas de sesión; incluye `07 nov` únicamente en conteo de `MISSING_SIDE_NO_FILL`).
- **`Test` (cerrado hasta la ejecución):** `2026-11-13` (`1` día hábil inédito con `2` ventanas — `midday` y `close` — y expansión de lista a `23+` emisoras, `40` observaciones válidas de sesión = `37.4%` del total válido).

| Bloque | Regla de evaluación | Criterio `PASS` | Condición de abstención o `FAIL` |
|---|---|---|---|
| **A. Spreads e intervalos por cubeta (`Local` vs. `SIC`)** | MAE en bps sobre `Test`, cobertura empírica del intervalo nominal `80%` (`q10–q90` de residuales o cuantiles de `Train`), conteo `N` desduplicado. | `N >= 30` en `Train` o muestra desduplicada declarada para publicar intervalo; en `Test`, **MAE modelo < MAE mediana `Train`** y cobertura empírica del intervalo `80%` en **`[70%, 90%]`**. Con `N_days_test = 1`, los ICs en `Test` se calculan por **cluster-bootstrap sobre emisora** y se prohíbe presentarlos como validación multi-mes. | Si `N < 30` en la granularidad declarada (esperado en `Local` a nivel día con `~28`): emitir **`INSUFFICIENT_DATA`** y **no publicar intervalo** de esa clase. Si MAE no mejora mediana → usar mediana simple por clase. Si cobertura sale de `[70%, 90%]` → publicar punto sin intervalo. |
| **B. `MISSING_SIDE_NO_FILL` y contraste vs. pisos provisionales** | Todas las `132` filas (`07–13 nov`). | Desglose exacto de tasa sin lado por cubeta/sesión/motivo y comparación descriptiva contra los pisos provisionales (`8.638 bps` Local / `169.369 bps` SIC) sin modificar los pisos del protocolo. | Cualquier fila perdida, duplicado sin colapsar o reclasificación con `*` = **`FAIL`**. |
| **C. Utilidad de estimadores OHLC (`spreads.py` CS y AR)** | Contraste de Corwin–Schultz y Abdi–Ranaldo (`ar_window=20`, solo pares con OHLCV válido en `MXN` y serie `USD` separada) vs. spreads bid/ask observados al cierre/sesión. | **Spearman ρ ≥ 0.50** (con sesgo mediano acotado y residual p10–p90 reportado) sobre ≥15 pares `MXN` válidos por cubeta, informando fracción exacta de barras con `H > L & volume > 0`. | Si `ρ < 0.50` o cobertura de barras/pares `< 15`: **declarar el estimador `OHLC_PROXY_REJECTED`** (inutilizable para predecir spread fino) y conservar medianas observadas / pisos provisionales. |
| **D. Desviación de `202` fills reales vs. cierre diario RAW** | Todas las `202` operaciones (`06/OCT..06/NOV`) frente al cierre oficial RAW de Actinver de su fecha + comisión `11.60 bps`. | Conciliación **`202/202`** contra RAW de la fecha exacta, separando costo explícito de comisión y desviación precio-ejecución vs. cierre diario en bps por fecha y tamaño de orden (reportando que `190/202` son del `06/OCT`). | Faltantes de cruce RAW o presentar la desviación contra cierre diario como "slippage vs. midpoint" = **`FAIL`**. |
| **E. Prueba nula de ML (`ml.py`) + PPC rivales (`N = 1,421`)** | Panel diario `2022–2026` (`≥504` sesiones, embargo `20`, `≥30` emisoras) con **`B = 200`** permutaciones independientes de retornos futuros (mismo esquema causal) + `rivals_posterior.py` contra ranking definitivo `N=1,421`. | Tasa empírica de falso rechazo positivo al `5%` nominal contenida en **`[2.0%, 9.0%]`**; estimar **IC mínimo detectable (80% potencia)**; calibración PPC reproduciendo `#1, #2, #3, #13` declarando no-identificabilidad poblacional. | Look-ahead en features/etiquetas, tasa de falsa alarma > 9% o determinismo roto bajo semilla fija = **`FAIL`**. |

---

## 3. Afirmaciones estrictamente prohibidas en los reportes derivados

1. Declarar o sugerir alfa real, Sharpe neto positivo o superioridad de estrategias de retorno sobre `3/N` usando datos gratuitos `2022–2026` o paneles `2018–2026` sin bajas.
2. Extrapolar el costo/slippage observado en órdenes pequeñas de una sola cuenta del torneo a capital institucional o tamaños no muestreados.
3. Tratar la desviación fill-vs-cierre de octubre–noviembre como slippage contra libro intradía bid/ask.
4. Generalizar estacionalidad o estabilidad anual de spreads a partir de `5` días hábiles de noviembre.
5. Inferir la mezcla completa de estrategias de los `1,421` rivales a partir de una sola edición del certamen.
