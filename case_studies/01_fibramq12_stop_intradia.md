# Caso 1 · `FIBRAMQ 12` y el falso disparo de stop intradía (Lección de proceso)

> **Etiqueta:** Lección de proceso y control operativo (post-mortem de un evento real del `06 nov 2026`). **No** constituye prueba de desempeño de una estrategia ni evidencia estadística multi-evento.

---

## 1. Qué ocurrió (hechos verificados)

| Variable | Valor observado | Referencia |
|---|---:|---|
| Posición en cartera | `1,803` CBFIs (`FIBRAMQ 12`) | Costo neto `$81,415.58 MXN` (`$45.16` promedio; `~9.8%` del capital accionario) |
| Contexto corporativo (2.ª OPA) | `98.12%` de participación reportada | Comunicado BMV del `03 nov 2026` (OPA en efectivo a `$44.00 MXN`; remanente aritmético `1.88%`, riesgo de cancelación/desliste posterior) |
| Lectura intradía (`06 nov 2026`, `11:08` CDMX) | **`$38.23 MXN`** | Caída intradía de **`-13.11%`** frente a `$44.00` (log-retorno `-0.1406`); mínimo de barra SiBolsa `$38.30` |
| Cierre reportado del mismo día (`06 nov` / portal `07 nov`) | **`$44.00 MXN`** | Volumen de la sesión `3,825,248` títulos; la caída intradía **no se retuvo al cierre** |
| Nivel de alerta mecánica previa | `$41.88 MXN` | Cruzado intradía (`$38.23 < $41.88`), pero **no** al cierre (`$44.00 > $41.88`) |

---

## 2. Impacto contrafactual de un stop intradía automático

Si un sistema automático hubiera vendido los `1,803` CBFIs al precio de pantalla intradía (`$38.23 MXN`, con la comisión+IVA observada de `11.60 bps` por lado):

- **Valor de liquidación bruto intradía:** `1,803 × $38.23 = $68,928.69 MXN` (neto tras comisión+IVA: `$68,848.73 MXN`).
- **Valor al cierre del mismo día (`$44.00`):** `1,803 × $44.00 = $79,332.00 MXN`.
- **Pérdida innecesaria frente al cierre del mismo día:** **`$10,403.31 MXN`** brutos (`$10,483.27 MXN` incluyendo comisión de venta), equivalente a **`~105 bps` sobre el capital inicial de `$1,000,000 MXN`** destruidos en una sola orden por liquidez fragmentada post-OPA.
- **Pérdida cristalizada frente al costo de compra (`$81,415.58`):** **`-$12,566.85 MXN` (`-15.44%`)**, frente a una minusvalía no realizada de apenas `-$2,083.58 MXN` (`-2.56%`) al cierre de `$44.00`.

---

## 3. Controles operativos que nacieron de esta incidencia

En lugar de reaccionar con venta de pánico o activar una regla mecánica de compra por caída extrema (`-2.5σ`), el episodio originó **dos reglas duras de control de riesgo**:

1. **Evaluación de stops exclusivamente al cierre (con libro verificado):** ninguna regla de salida se dispara sobre precios intradía con libro delgado. En `reto-quant-v2`, las decisiones operan sobre cortes de cierre con verificación explícita de puntas válidas (`bid`, `ask`, tamaños positivos).
2. **Filtro de eventos corporativos binarios (OPA / riesgo de desliste / suspensión):** cuando una emisora supera el umbral de baja flotación por OPA (`≥ 95%`), se **desactivan** las señales estadísticas automáticas (tanto *mean-reversion* como stops mecánicos) y la posición pasa a regla documental explícita: salida únicamente ante aviso formal BMV/CNBV de cancelación o suspensión inminente mientras el instrumento siga operable.

---

## 4. Cómo se explica en 2 minutos (enfoque Riesgos)
> *"Durante el Reto Actinver tuve una posición cercana al 10% en `FIBRAMQ 12` justo después de una OPA con 98.1% de aceptación. A mediodía la pantalla marcó `-13.1%` (`$38.23`), cruzando nuestro umbral de alerta, pero cerró ese mismo día en `$44.00`. Un stop intradía automático habría quemado más de `$10,400 MXN` (~1% del portafolio completo) por un barrido de liquidez en un evento binario. De ahí nacieron dos controles formales: evaluar stops únicamente al cierre y excluir emisoras en eventos corporativos binarios de cualquier regla estadística automática."*
