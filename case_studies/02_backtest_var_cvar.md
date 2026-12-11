# Caso 2 · Backtest de VaR y CVaR (Histórico 250d vs. EWMA `λ = 0.94`)

> **Pre-declaración metodológica:** Antes de ejecutar las métricas, fijamos la cartera hipotética de pesos constantes por costo correspondiente a las **14 posiciones accionarias del Reto Actinver 2026 con historial completo `2022-11-14`–`2026-11-11`** (`99.23%` del capital accionario invertido, evaluado al `100%` invertido sin amortiguación de caja; `SIGMAF A` [`0.77%`, renombrada desde `ALFAA` el `2025-12-17` con solo `202` barras] queda fuera para evitar empalmes no auditados). Evaluamos estrictamente de forma causal dos modelos estándar de riesgo de mercado con ventana inicial de `W = 250` sesiones —**Simulación Histórica (250d)** y **RiskMetrics EWMA Normal (`λ = 0.94`)**— a niveles **`95%`** y **`99%`**, reportando excepciones, pruebas de **Kupiec (POF)** y **Christoffersen (independencia y cobertura condicional)**, **semáforo de Basilea** (últimos `250` días al `99%`) y la razón de severidad de colas **ES/VaR**.

---

## 1. Resumen de resultados (`n = 559` días OOS, `13 feb 2024 – 11 nov 2026`)

Panel común: `810` sesiones de precio (`809` retornos diarios, `15 nov 2022 – 11 nov 2026`; retorno anualizado hipotético `+23.72%`, volatilidad anualizada `12.94%`, peor sesión diaria **`-4.52%` el `2025-04-07`**).

| Modelo y nivel | Excepciones (`obs / esp`) | Tasa obs. | Kupiec `p` (UC) | Christoffersen `p` (Ind / CC) | `ES / VaR` pronost. | Pérdida real / VaR (en exc.) | Basilea últimos `250d` (`sep 2025 – nov 2026`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Histórico 250d — 95%** | `24 / 27.95` | `4.29%` | `0.433` | `0.373 / 0.494` | `1.51×` | `1.69×` | `8 / 12.5` (`p = 0.163`) |
| **EWMA (`λ=0.94`) — 95%** | `21 / 27.95` | `3.76%` | `0.159` | `0.813 / 0.361` | `1.25×` | `1.43×` | `9 / 12.5` (`p = 0.286`) |
| **Histórico 250d — 99%** | **`10 / 5.59`** | **`1.79%`** | `0.092` | `0.164 / 0.091` | `1.27×` | **`1.52×`** | `2 / 2.5` → **VERDE** |
| **EWMA (`λ=0.94`) — 99%** | **`8 / 5.59`** | **`1.43%`** | `0.336` | `0.096 / 0.158` | `1.15×` | **`1.40×`** | `3 / 2.5` → **VERDE** |

*(Artefacto agregado verificable sin precios crudos: [artifacts/case2-var-cvar-backtest-summary.json](../artifacts/case2-var-cvar-backtest-summary.json); implementación y pruebas causales en [src/reto_quant_v2/var_backtest.py](../src/reto_quant_v2/var_backtest.py) y [tests/test_var_backtest.py](../tests/test_var_backtest.py).)*

![Backtest VaR/CVaR de cartera fija de 14 emisoras](../figures/04_backtest_var_cvar.png)

---

## 2. Tres lecturas clave de riesgo de mercado

1. **Adaptación de volatilidad (`EWMA` vs. `Histórico 250d`):** en el choque de abril 2025 (`-4.52%` el `07 abr 2025`), EWMA (`λ = 0.94`) ajustó su umbral mucho más rápido y registró menos rupturas al 99% (`8` vs. `10`) que Simulación Histórica, cuyo cuantil de 250 días tarda en reaccionar cuando un régimen tranquilo cambia bruscamente.
2. **Las colas reales superan el supuesto Normal (puente directo con CVaR):** en EWMA Normal al `99%`, la razón teórica `ES / VaR` es fija en **`1.15×`**, pero en los días que sí hubo excepción la pérdida realizada promedió **`1.40×`** el VaR (`2.24%` real frente a `1.83%` de ES pronosticado — una subestimación de severidad de **`+22%`**). Incluso en Simulación Histórica (`1.27×` pronosticado vs. `1.52×` realizado), la cola extrema superó en `+20%` al ES esperado. Esto justifica por qué la gestión moderna de riesgo complementa VaR con **CVaR/ES** y distribuciones de colas pesadas (*t* de Student / *Filtered Historical Simulation*).
3. **Baja potencia estadística al `99%` (el mismo fenómeno del `MDIC`):**
   - Sobre `559` días, Histórico 99% casi **duplicó** la tasa nominal de excepciones (`1.79%` vs. `1.00%`, `10` vs. `5.59`) y aun así Kupiec **no rechazó al 5%** (`p = 0.092`).
   - En la ventana regulatoria estándar de **`250` días** al `99%` solo se esperan **`2.5` excepciones**, de modo que la zona **VERDE** de Basilea (`0–4` excepciones) admite errores sustanciales de especificación sin disparar alerta.

---

## 3. Advertencias obligatorias de interpretación

- **Cartera fija retrospectiva y régimen mayormente alcista:** los pesos se fijaron con la composición de cierre del concurso sobre un periodo `2022–2026` predominantemente alcista (`+23.7%` anualizado) y con **sesgo de supervivencia** en la selección del universo. Los resultados son un diagnóstico del comportamiento de los modelos de riesgo, **no** una validación de desempeño futuro.
- **Cobertura `14/15` emisoras sin caja:** al omitir el `~17%` de caja real del concurso, los niveles de VaR/ES expresados en `%` representan el riesgo puro de la pata accionaria (un portafolio con `17%` en efectivo escalaría el VaR/ES por `~0.83×`).
