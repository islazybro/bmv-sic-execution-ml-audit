# Caso 1 · `FIBRAMQ 12` y el falso disparo de stop intradía

> **Alcance:** Post-mortem de un evento operativo real (`06 nov 2026`). Se documenta como **lección de proceso y criterio de control**, no como validación estadística de una regla ni evidencia de desempeño.

---

## 1. Hechos observados (fuentes públicas de mercado y libro propio)

| Concepto | Dato | Detalle |
|---|---|---|
| Posición en cartera | `1,803` CBFIs (`FIBRAMQ 12`) | Costo neto total `$81,415.58 MXN` (costo promedio con comisión de entrada: `$45.16 MXN` por CBFI; `≈ $45.10` sin comisión; `≈ 9.8%` de mi cartera accionaria invertida y `≈ 8.1%` del capital inicial de `$1,000,000`) |
| Contexto corporativo (2.ª OPA) | `98.12%` de aceptación | Aviso público BMV (`03 nov 2026`): oferta en efectivo a `$44.00 MXN`; flotante residual aritmético de `1.88%`, con riesgo de cancelación o desliste |
| Mínimo intradía de barra de mercado (`06 nov 2026`) | **`$38.30 MXN`** | Caída intradía de **`-12.95%`** frente a `$44.00` (cruce por debajo del umbral de alerta previa de `$41.88`) |
| Cierre del mismo día (`06 nov 2026`) | **`$44.00 MXN`** | Volumen de la sesión: `3,825,248` títulos; la caída intradía se revirtió por completo antes del cierre |

---

## 2. Desglose contrafactual de un stop intradía

Suponiendo una venta automática de los `1,803` CBFIs al mínimo intradía público (`$38.30 MXN`) con la comisión+IVA observada de `11.60 bps` (`0.1160%`) por lado:

| Concepto | Fórmula | Importe (`MXN`) | Relativo |
|---|---|---:|---:|
| Liquidación bruta intradía | `1,803 × $38.30` | `$69,054.90` | — |
| Comisión + IVA de venta (`11.60 bps`) | `$69,054.90 × 0.001160` | `$80.10` | `0.8 bps` sobre `$1,000,000` |
| Liquidación neta intradía | `$69,054.90 − $80.10` | `$68,974.80` | — |
| Valor de la posición al cierre (`$44.00`) | `1,803 × $44.00` | `$79,332.00` | — |
| **Diferencia bruta frente al cierre** | `1,803 × ($44.00 − $38.30)` | **`$10,277.10`** | **`102.8 bps`** sobre capital inicial (`$1,000,000`) |
| **Diferencia neta frente al cierre (con comisión)** | `$10,277.10 + $80.10` | **`$10,357.20`** | **`103.6 bps`** (`≈ 104 bps` sobre `$1,000,000`) |
| Pérdida cristalizada vs. costo neto (`$81,415.58`) | `$68,974.80 − $81,415.58` | **`-$12,440.78`** | **`-15.28%`** (incluye comisiones de entrada y salida) |
| Minusvalía no realizada al cierre vs. costo neto | `$79,332.00 − $81,415.58` | **`-$2,083.58`** | **`-2.56%`** (incluye comisión de entrada; sin venta) |

---

## 3. Controles derivados y su costo simétrico

A partir de este episodio se fijaron dos controles operativos:

1. **Evaluación de stops al cierre (con libro verificado):** ninguna salida mecánica se dispara por precios intradía aislados en libros delgados; las decisiones se evalúan sobre cortes de cierre con verificación de puntas bilaterales (`bid`, `ask` y tamaños positivos).
2. **Filtro de eventos corporativos binarios:** cuando una emisora supera el umbral de baja flotación por OPA (`≥ 95%`), se desactivan tanto señales estadísticas de reversión a la media como stops mecánicos, y la posición queda sujeta a seguimiento documental de avisos BMV/CNBV de cancelación o suspensión.

**Límite importante (por qué esto es juicio operativo y no validación):**
- Este análisis parte de **una sola observación elegida a posteriori (`n = 1`)**, justamente porque el precio volvió a `$44.00` al cierre.
- Evaluar stops únicamente al cierre también tiene una contraparte real: **deja al portafolio expuesto a absorber un desplome intradía genuino que no se revierta**. Sin una serie histórica intradía tick a tick no es posible cuantificar ese costo simétrico ni probar que "solo cierre" domine en general. Los dos controles anteriores son decisiones explícitas de gobierno operativo, no una regla validada empíricamente.
