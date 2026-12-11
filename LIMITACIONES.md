# Limitaciones metodológicas, muestrales y económicas

## 1. Tamaño muestral de fricción en vivo (`07–13 nov 2026`)
- La evidencia de spreads y puntas ausentes (`n = 134` lecturas, `n = 107` bilaterales válidas) proviene de **5 días hábiles** en condiciones de cuenta individual.
- El holdout del `13 nov 2026` quedó consumido (`1` día OOS), por lo que la mejora de MAE en BMV Local (`15.36` vs. `24.56 bps`) permanece clasificada como **`EXPLORATORY`**, no como evidencia confirmatoria multi-mes.
- Los protocolos prospectivos posteriores (`v1.1` y `v1.2`) se cerraron formalmente como incompletos (`CLOSED_INCOMPLETE_PROVIDER_ACCESS_EXPIRED` el `11 dic 2026`) tras indisponibilidad operativa de inicios de diciembre y la expiración de la cuenta demo en SiBolsa, sin romper cegamiento ni fabricar registros.

## 2. Censura de puntas y proxies OHLC
- En `11.86%` (`7/59`) de las lecturas Local y `26.67%` (`20/75`) del SIC faltó al menos una punta (`MISSING_SIDE_NO_FILL`). Los cuantiles condicionales a cotización bilateral son cotas inferiores conservadoras: el spread incondicional no está identificado cuando falta contraparte.
- El estimador OHLC de Abdi–Ranaldo en `SIC|MXN` mostró `ρ = 0.5385` (`n = 15`, `p = 0.0383` nominal, subestimación mediana `≈ 34.6 bps`), pero **no se adoptó** para evitar falsos positivos por pruebas múltiples (`24` variantes bajo ajuste de Holm).

## 3. Potencia estadística, sesgo de supervivencia y orden de magnitud económico
- El panel histórico del concurso (`809` sesiones × `195` activos, `15 nov 2022 – 11 nov 2026`) contiene únicamente emisoras activas al cierre (sesgo de supervivencia) y arroja **`MDIC = +0.0576`** a `80%` de potencia: no permite concluir ni existencia ni ausencia de alfa pequeño (`IC` observado `-0.00715`).
- Aunque la auditoría de profundidad (`2018–2026`, `8` emisoras mexicanas deslistadas verificadas por ISIN) está probada offline, **no se adquirió suscripción comercial** (`authorized_to_fit: false`). Como orden de magnitud, incluso si 8 años redujeran el `MDIC` hacia `≈ 0.023`, una señal semanal con `IC ≈ 0.03` y `σ_5d ≈ 3.5%` generaría `≈ 15 bps/semana` brutos, insuficientes frente a `≈ 34 bps` ida y vuelta en Local o `≈ 180+ bps` en SIC.

## 4. Alcance del backtest VaR/CVaR, verificaciones sintéticas y módulos archivados
- El backtest VaR/CVaR (`n = 559` días OOS) evalúa una cartera hipotética retrospectiva de pesos constantes (rebalanceo diario implícito) sobre 14 emisoras sobrevivientes sin caja. Por el sesgo de supervivencia, la cola izquierda real de una cartera prospectiva puede ser más severa; las `310` ventanas móviles de 250 días del semáforo estilo Basilea se traslapan en 249 días (miden persistencia, no evidencia independiente ni validación regulatoria); la brecha `ES/VaR` al `99%` se apoya en `n = 10` y `n = 8` excepciones (orden de magnitud, respaldado en dirección por `n = 24` y `n = 21` al `95%`); y el hecho de que ningún `p`-valor rechace al `5%` no demuestra que el modelo sea adecuado dada la baja potencia.
- La tabla de `16` escenarios de sensibilidad a costos (`12` ventanas sintéticas comunes) es una **verificación mecánica del modelo de costos**, no evidencia de desempeño real de mercado.
- Los prototipos previos de calibración ABC de rivales (`rivals_posterior.py`, conclusión `NON_IDENTIFIABLE` con una sola edición) y ejecución sombra bloqueada (`shadow.py`) se retiraron de `main` y quedaron en el tag `archive/v1-tournament-prototypes`.
- La desviación mediana de los `202` fills reales frente al cierre diario (`+61.94 bps`, `06 oct – 06 nov 2026`) se concentra en una sola fecha (`190/202` el `06 oct 2026`) y carece de midpoint intradía; se reporta solo como orden de magnitud y queda fuera de los insumos de costos.
