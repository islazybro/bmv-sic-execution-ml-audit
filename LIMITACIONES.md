# Limitaciones metodológicas, muestrales y económicas

Este proyecto prioriza la honestidad estadística sobre resultados artificialmente favorables. Las limitaciones principales de la evidencia actual son:

## 1. Tamaño muestral de fricción en vivo (`07–13 nov 2026`)
- La evidencia de spreads y puntas ausentes (`134` lecturas, `107` bilaterales válidas) proviene de **5 días hábiles** con montos de cuenta individual del concurso (`Reto Actinver 2026`).
- El holdout del `2026-11-13` quedó consumido (`1` día OOS), por lo que la mejora de MAE en BMV Local (`15.36` vs. `24.56 bps`) permanece clasificada como **`EXPLORATORY`**, no como evidencia confirmatoria multi-mes.
- Los protocolos prospectivos posteriores (`v1.1` y `v1.2`) se cerraron formalmente como incompletos (`CLOSED_INCOMPLETE`) tras la indisponibilidad operativa de inicios de diciembre y la expiración de la cuenta demo del torneo en SiBolsa (`2026-12-11`), sin romper cegamiento ni fabricar datos.

## 2. Censura de puntas y proxies OHLC
- En `11.86%` de las lecturas Local y `26.67%` del SIC faltó al menos una punta (`MISSING_SIDE_NO_FILL`). Los cuantiles de spread condicionales a cotización bilateral son cotas inferiores conservadoras: el spread incondicional no está identificado cuando el libro carece de contraparte.
- El estimador OHLC de Abdi–Ranaldo en `SIC|MXN` mostró `ρ = 0.5385` (`n = 15`, `p = 0.0383` nominal, subestimación mediana `~34.6 bps`), pero **no se adoptó** para evitar falsos positivos por pruebas múltiples (`24` variantes en familia Holm).

## 3. Potencia estadística, sesgo de supervivencia y economía de rotación
- El panel histórico gratuito del concurso (`809` sesiones × `195` activos, `2022–2026`) solo contiene emisoras activas al cierre del certamen (sesgo de supervivencia) y arroja **`MDIC = 0.0576`** a 80% de potencia: no permite concluir ni existencia ni ausencia de alfa pequeño (`IC` real observado `-0.00715`).
- Aunque la arquitectura de auditoría histórica (`2018–2026`, `8` emisoras mexicanas deslistadas verificadas por ISIN) ya está probada offline, **no se compró suscripción comercial de datos** (`authorized_to_fit: false`): incluso si 8 años redujeran el `MDIC` a `~0.023`, una señal semanal con `IC ≈ 0.03` y `σ_5d ≈ 3.5%` generaría `~15 bps/semana` brutos, insuficientes para cubrir `~34 bps` de round-trip en Local o `~180+ bps` en SIC.

## 4. Alcance de módulos experimentales
- Módulos como `rivals_posterior.py` (ABC sobre `1` edición del torneo, resultado `NON_IDENTIFIABLE`), `shadow.py` y el modo logístico de `friction_ml.py` se conservan como prototipos verificados sobre fixtures sintéticos, **no** como modelos calibrados en producción.
- La desviación mediana de los `202` fills reales frente al cierre diario (`+61.94 bps`) está concentrada en una sola fecha (`190/202` el `2026-10-06`) y carece de midpoint intradía; se reporta solo como orden de magnitud y queda excluida de los insumos de costos.
