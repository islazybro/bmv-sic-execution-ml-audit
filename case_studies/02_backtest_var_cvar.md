# Caso 2 · Backtest de VaR y CVaR (Histórico 250d vs. EWMA `λ = 0.94`)

**Resumen en tres puntos (`n = 559` días fuera de muestra, `feb 2024 – nov 2026`):**
1. **Al `95%`**, las excepciones observadas (`24` en Histórico y `21` en EWMA frente a `27.95` esperadas) resultan ligeramente conservadoras.
2. **Al `99%`**, ambos modelos presentan subcobertura (`10` y `8` rupturas frente a `5.59` esperadas) y picos de `8` y `6` excepciones en ventanas móviles de `250` días.
3. **En ambos niveles**, cuando el VaR se rompe, las pérdidas reales son más severas que el Expected Shortfall pronosticado (`+11.4%` a `+14.0%` al `95%`; `≈ +20%` a `+22%` como orden de magnitud al `99%`).

> **Pre-declaración y supuestos:** Antes de correr las pruebas se fijó una cartera hipotética de **pesos constantes** (equivalente a rebalanceo diario implícito) basada en la composición de cierre de **14 de las 15 emisoras accionarias** del Reto Actinver 2026 con historial común completo (`14 nov 2022 – 11 nov 2026`, `99.23%` del capital accionario invertido; se excluye `SIGMAF A` [`0.77%`], renombrada desde `ALFAA` el `17 dic 2025` con solo `202` sesiones, para no empalmar series sin auditoría). La evaluación corre al `100%` invertido en acciones, sin el colchón de `≈ 17%` de caja del concurso (incluir esa caja escalaría el VaR y el ES totales por `≈ 0.83×`). Se comparan dos modelos estrictamente causales con ventana inicial `W = 250` —**Simulación Histórica (250d)** y **RiskMetrics EWMA Normal (`λ = 0.94`)**— a niveles `95%` y `99%`.
>
> **Sesgo de selección:** las 14 emisoras son activos sobrevivientes elegidos retrospectivamente en un periodo mayormente alcista; por ello, la cola izquierda real de una estrategia prospectiva probablemente sea **más severa** que la medida aquí.

---

## 1. Hallazgo principal: subestimación de la severidad de colas (`ES / VaR`)

Panel común: `810` sesiones de precio (`809` retornos diarios, `15 nov 2022 – 11 nov 2026`, volatilidad anualizada `12.94%`, peor sesión diaria **`-4.52%` el `07 abr 2025`**) y **`n = 559` días fuera de muestra (`13 feb 2024 – 11 nov 2026`)**.

Más allá de contar rupturas, el diagnóstico más informativo para riesgo de mercado es cuánto pierde la cartera **cuando el VaR se rompe**:

- **Al `99%` (orden de magnitud, muestra pequeña y agrupada):**
  - **EWMA Normal (`n = 8` excepciones):** razón teórica `ES / VaR` fija en **`1.15×`**, frente a una pérdida realizada media de **`1.40×`** el VaR (`2.24%` real vs. `1.83%` de ES pronosticado: **`≈ +22%` sobre el ES**).
  - **Simulación Histórica 250d (`n = 10` excepciones):** razón pronosticada de **`1.27×`**, frente a **`1.52×`** realizado (`2.36%` real vs. `1.96%` de ES pronosticado: **`≈ +20%` sobre el ES**).
  - *Nota muestral:* con solo `8` y `10` rupturas (varias concentradas en abril de 2025), estas cifras al `99%` deben leerse como **orden de magnitud** y no como estimadores precisos; un bootstrap simple sobre tan pocos eventos agrupados subestimaría la incertidumbre.
- **Consistencia direccional al `95%` (mayor soporte muestral):** la subestimación aparece en la misma dirección con más del doble de observaciones: **`+11.4%`** sobre el ES pronosticado en Simulación Histórica (`n = 24` excepciones, `1.69×` vs. `1.51×` VaR) y **`+14.0%`** en EWMA Normal (`n = 21` excepciones, `1.43×` vs. `1.25×` VaR).

Esta consistencia en ambos niveles justifica complementar VaR con **Expected Shortfall (CVaR)** y distribuciones de colas pesadas (*t* de Student o *Filtered Historical Simulation*).

---

## 2. Tabla completa de backtest y semáforo móvil estilo Basilea (`310` ventanas traslapadas de 250d)

| Modelo y nivel | Excepciones (`obs / esp`) | Tasa obs. | Kupiec `p` | Christoffersen `p` (Ind / CC) | `ES / VaR` pronost. | Pérdida real / VaR (en exc.) | Semáforo móvil estilo Basilea `250d` (`310` ventanas traslapadas) | Últimos `250d` (`sep 2025 – nov 2026`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Histórico 250d — 95%** | `24 / 27.95` | `4.29%` | `0.433` | `0.373 / 0.494` | `1.51×` | `1.69×` | N/A (`95%`) | `8 / 12.5` (`p = 0.163`) |
| **EWMA (`λ=0.94`) — 95%** | `21 / 27.95` | `3.76%` | `0.159` | `0.813 / 0.361` | `1.25×` | `1.43×` | N/A (`95%`) | `9 / 12.5` (`p = 0.286`) |
| **Histórico 250d — 99%** | **`10 / 5.59`** | **`1.79%`** | `0.092` | `0.164 / 0.091` | `1.27×` | **`1.52×`** | **AMARILLO en `138/310` (`44.5%`)**, pico **`8` exc.** (`0` ROJO) | `2 / 2.5` (VERDE) |
| **EWMA (`λ=0.94`) — 99%** | **`8 / 5.59`** | **`1.43%`** | `0.336` | `0.096 / 0.158` | `1.15×` | **`1.40×`** | **AMARILLO en `162/310` (`52.3%`)**, pico **`6` exc.** (`0` ROJO) | `3 / 2.5` (VERDE) |

*(Artefacto agregado verificable sin precios crudos: [artifacts/case2-var-cvar-backtest-summary.json](../artifacts/case2-var-cvar-backtest-summary.json); código y pruebas causales en [src/reto_quant_v2/var_backtest.py](../src/reto_quant_v2/var_backtest.py) y [tests/test_var_backtest.py](../tests/test_var_backtest.py).)*

![Backtest VaR/CVaR y semáforo móvil estilo Basilea](../figures/04_backtest_var_cvar.png)

---

## 3. Semáforo móvil, episodio de abril 2025 y potencia estadística

1. **Semáforo móvil estilo Basilea sobre cartera hipotética (ventanas traslapadas, no validación regulatoria):** evaluar únicamente el corte final (`sep 2025 – nov 2026`, zona VERDE con `2` y `3` rupturas) oculta el deterioro intermedio. Al recorrer las `310` ventanas móviles de `250` días sobre los `559` días OOS, Histórico alcanzó un pico de **`8` excepciones** (`138/310` ventanas en AMARILLO, `44.5%`) y EWMA un pico de **`6` excepciones** (`162/310` en AMARILLO, `52.3%`), con `0` ventanas en ROJO. Como dos ventanas consecutivas comparten `249` de `250` días, esos porcentajes miden **cuánto tiempo permanece un episodio de estrés dentro de la ventana móvil**, no `310` pruebas independientes.

2. **Episodio ilustrativo de abril de 2025 (reactividad vs. prociclicidad):** el único par de excepciones consecutivas (`n11 = 1`) en ambos modelos ocurre en la primera semana de abril de 2025, lo que acerca el `p`-valor de Christoffersen a `0.09` en el `99%`:

   | Fecha (sesión en panel común) | Retorno cartera | Hist 99% VaR (¿exc.?) | EWMA 99% VaR (¿exc.?) |
   |---|---:|---:|---:|
   | `2025-04-03` | **`-3.77%`** | `1.62%` (**Sí**) | `1.74%` (**Sí**) |
   | `2025-04-07` | **`-4.52%`** | `1.67%` (**Sí**) | `2.73%` (**Sí**) |
   | `2025-04-10` | **`-3.10%`** | `2.06%` (**Sí**) | **`5.18%` (No)** |

   Este día ilustra la mecánica de cada estimador, no una superioridad general: EWMA reaccionó de inmediato subiendo el VaR 99% a `5.18%` y evitó la tercera ruptura del `10 abr`, pero esa misma velocidad conlleva el **costo de prociclicidad** (inflar límites de riesgo justo después del choque), mientras que Histórico 250d es más estable pero tardó en absorber el nuevo régimen (`2.06%`, acumulando tres rupturas en una semana).

3. **Interpretación de `p`-valores con baja potencia:** en la tabla anterior **ningún `p`-valor rechaza al `5%`; con esta potencia, eso no demuestra que el modelo sea adecuado**. Al `99%`, Histórico casi duplicó la tasa nominal de rupturas (`1.79%` vs. `1.00%`, `10` vs. `5.59`) y Kupiec dio `p = 0.092`; en ventanas de `250` días solo se esperan `2.5` excepciones, por lo que las pruebas formales tienen poca capacidad para descartar modelos mal calibrados.
