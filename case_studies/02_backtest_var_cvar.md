# Caso 2 · Backtest de VaR y CVaR (Histórico 250d vs. EWMA `λ = 0.94`)

> **Pre-declaración y supuestos:** Antes de correr las pruebas se fijó una cartera hipotética de **pesos constantes** (equivalente a rebalanceo diario implícito) basada en la composición de cierre de **14 de las 15 emisoras accionarias** del Reto Actinver 2026 con historial común completo (`14 nov 2022 – 11 nov 2026`, `99.23%` del capital accionario invertido; se excluye `SIGMAF A` [`0.77%`], renombrada desde `ALFAA` el `17 dic 2025` con solo `202` sesiones, para no empalmar series sin auditoría). La evaluación corre al `100%` invertido en acciones, sin el colchón de `≈ 17%` de caja del concurso (incluir esa caja escalaría el VaR y el ES totales por `≈ 0.83×`). Se comparan dos modelos estrictamente causales con ventana inicial `W = 250` —**Simulación Histórica (250d)** y **RiskMetrics EWMA Normal (`λ = 0.94`)**— a niveles `95%` y `99%`.
>
> **Sesgo de selección:** las 14 emisoras son activos sobrevivientes elegidos retrospectivamente en un periodo mayormente alcista; por ello, la cola izquierda real de una estrategia prospectiva probablemente sea **más severa** que la medida aquí.

---

## 1. Hallazgo principal: subestimación de la severidad de colas (`ES / VaR`)

Panel común: `810` sesiones de precio (`809` retornos diarios, `15 nov 2022 – 11 nov 2026`, volatilidad anualizada `12.94%`, peor sesión diaria **`-4.52%` el `07 abr 2025`**) y **`n = 559` días fuera de muestra (`13 feb 2024 – 11 nov 2026`)**.

Más allá de contar rupturas, el resultado central para gestión de riesgo es cuánto pierde la cartera **cuando el VaR 99% se rompe**:

- En **EWMA Normal al `99%`**, la razón teórica `ES / VaR` es fija en **`1.15×`**, pero en los `8` días con excepción la pérdida realizada promedió **`1.40×`** el VaR (`2.24%` real frente a `1.83%` de ES pronosticado: **`+22%` de subestimación**).
- En **Simulación Histórica al `99%`**, la razón pronosticada fue `1.27×`, pero en los `10` días con excepción la pérdida realizada promedió **`1.52×`** el VaR (`2.36%` real frente a `1.96%` de ES pronosticado: **`+20%` de subestimación**).

Ambos modelos subestiman la severidad extrema en el 1% de peores días. Esto muestra por qué complementar VaR con **Expected Shortfall (CVaR)** y distribuciones de colas pesadas (*t* de Student o *Filtered Historical Simulation*) cambia el diagnóstico frente a revisar solo conteos de excepciones.

---

## 2. Tabla completa de backtest y semáforo móvil de Basilea (`310` ventanas de 250d)

| Modelo y nivel | Excepciones (`obs / esp`) | Tasa obs. | Kupiec `p` | Christoffersen `p` (Ind / CC) | `ES / VaR` pronost. | Pérdida real / VaR (en exc.) | Semáforo Basilea móvil `250d` (`310` ventanas) | Últimos `250d` (`sep 2025 – nov 2026`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Histórico 250d — 95%** | `24 / 27.95` | `4.29%` | `0.433` | `0.373 / 0.494` | `1.51×` | `1.69×` | N/A (`95%`) | `8 / 12.5` (`p = 0.163`) |
| **EWMA (`λ=0.94`) — 95%** | `21 / 27.95` | `3.76%` | `0.159` | `0.813 / 0.361` | `1.25×` | `1.43×` | N/A (`95%`) | `9 / 12.5` (`p = 0.286`) |
| **Histórico 250d — 99%** | **`10 / 5.59`** | **`1.79%`** | `0.092` | `0.164 / 0.091` | `1.27×` | **`1.52×`** | **AMARILLO en `138/310` (`44.5%`)**, pico **`8` exc.** (`0` ROJO) | `2 / 2.5` (VERDE) |
| **EWMA (`λ=0.94`) — 99%** | **`8 / 5.59`** | **`1.43%`** | `0.336` | `0.096 / 0.158` | `1.15×` | **`1.40×`** | **AMARILLO en `162/310` (`52.3%`)**, pico **`6` exc.** (`0` ROJO) | `3 / 2.5` (VERDE) |

*(Artefacto agregado verificable sin precios crudos: [artifacts/case2-var-cvar-backtest-summary.json](../artifacts/case2-var-cvar-backtest-summary.json); código y pruebas causales en [src/reto_quant_v2/var_backtest.py](../src/reto_quant_v2/var_backtest.py) y [tests/test_var_backtest.py](../tests/test_var_backtest.py).)*

![Backtest VaR/CVaR y semáforo móvil de Basilea](../figures/04_backtest_var_cvar.png)

---

## 3. Semáforo móvil, choque de abril 2025 y baja potencia estadística

1. **Mirar solo la última ventana de 250 días engaña:** al cierre (`sep 2025 – nov 2026`), ambos modelos terminan en zona **VERDE** (`2` y `3` excepciones). Sin embargo, al evaluar las **`310` ventanas móviles de 250 días** dentro de los `559` días OOS, ambos pasaron cerca de la mitad del periodo en zona **AMARILLA**:
   - **Histórico 250d (`99%`):** `138/310` ventanas en AMARILLO (`44.5%`), con un pico de **`8` excepciones en 250 días** (`2024-02-13` a `2025-06-03`, a dos rupturas de zona ROJA).
   - **EWMA (`λ = 0.94`, `99%`):** `162/310` ventanas en AMARILLO (`52.3%`), con un pico más contenido de **`6` excepciones en 250 días** (`2024-08-07` a `2025-11-03`).

2. **Qué ocurrió en abril de 2025 (agrupamiento de excepciones):** el único par de excepciones consecutivas (`n11 = 1`) en ambos modelos ocurre durante la primera semana de abril de 2025, explicando por qué el `p`-valor de Christoffersen cae cerca de `0.09` en el `99%`:

   | Fecha (sesión en panel común) | Retorno cartera | Hist 99% VaR (¿exc.?) | EWMA 99% VaR (¿exc.?) |
   |---|---:|---:|---:|
   | `2025-04-03` | **`-3.77%`** | `1.62%` (**Sí**) | `1.74%` (**Sí**) |
   | `2025-04-07` | **`-4.52%`** | `1.67%` (**Sí**) | `2.73%` (**Sí**) |
   | `2025-04-10` | **`-3.10%`** | `2.06%` (**Sí**) | **`5.18%` (No)** |

   Ante el cambio brusco de volatilidad, **EWMA actualizó su umbral a `5.18%` antes del `10 abr`** y evitó la tercera ruptura, mientras que **Histórico 250d** permaneció rezagado en `2.06%` y encadenó tres excepciones en una semana.

3. **No rechazar no significa que el modelo funcione:** ninguno de los 12 `p`-valores de Kupiec y Christoffersen cayó debajo de `0.05`, pero esa ausencia de rechazo refleja **baja potencia estadística**, no validación. Al `99%`, Histórico casi duplicó la tasa nominal de rupturas (`1.79%` vs. `1.00%`, `10` vs. `5.59`) y Kupiec arrojó `p = 0.092`; en ventanas regulatorias de 250 días solo se esperan `2.5` excepciones, por lo que el margen de error antes de disparar un rechazo formal es amplio.
