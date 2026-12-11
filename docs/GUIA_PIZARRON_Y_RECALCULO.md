# Guía de Pizarrón y Recálculo Independiente · `reto-quant-v2`

**Objetivo:** Dominar en 5 minutos (en pizarrón, Excel o pandas desde cero) las **3 cifras ancla** y la matemática real detrás del proyecto — sin depender de ninguna abstracción del código y conectándolo directo con riesgos bancarios y tu tesis de **CVaR**.

---

## 1. Las 3 cifras ancla (recalculadas en crudo con `recalculo_manual_3_cifras.py`)

Ejecuta el verificador reproducible de un solo comando para contrastar tú mismo las 3 cifras ancla y la sensibilidad de costos:

~~~powershell
python -B scripts/reproduce_showcase.py
~~~

| Cifra ancla | Valor exacto | Fórmula de pizarrón | Traducción de negocio (1 frase) |
|---|---|---|---|
| **Spread mediano SIC** | **`158.67 bps`** (`p75 = 374.4`, `p90 = 450.7`) | $\text{spread}_{\text{bps}} = \frac{\text{Ask} - \text{Bid}}{(\text{Ask}+\text{Bid})/2} \times 10{,}000$ | Entrar y salir de una emisora del SIC puede costar ~1.6% en mediana y hasta ~3.7%–4.5% en días poco líquidos. |
| **Punta ausente Local / SIC** | **Local `7/59 = 11.86%`** · **SIC `20/75 = 26.67%`** | $\hat{p} = \frac{\text{filas sin Bid o sin Ask}}{\text{filas totales observadas}}$ (con IC Wilson 95%) | En más de 1 de cada 4 lecturas del SIC falta una punta del libro; ignorar esa censura subestima el riesgo real de ejecución. |
| **MDIC (potencia 80%, $\alpha = 5\%$)** | **`+0.0576`** (IC Spearman) vs. observado **`-0.00715`** | $\text{MDIC} = (z_{1-\alpha} + z_{1-\beta}) \cdot \text{SD}_{\text{nula}} \approx (1.6449 + 0.8416) \times 0.02318 = 0.0576$ | Con 4 años de datos (`51` cortes de 5 días), la prueba no tiene potencia para detectar señales reales menores a `~5.8%` de IC. |

---

## 2. Cómo explicar en pizarrón los 3 conceptos técnicos (60 segundos cada uno)

### A) Permutación por bloques de 5 días (¿por qué NO permutar filas sueltas?)
* **Si revuelves filas al azar**, destruyes la correlación contemporánea entre acciones (el factor de mercado del día) y la autocorrelación semanal; eso hace que tu distribución nula sea artificialmente angosta y te da falsos positivos.
* **Qué hicimos:** permutamos **bloques completos de 5 sesiones** preservando intactas las correlaciones entre las `195` emisoras dentro de cada bloque y la volatilidad nativa de cada acción, repitiendo **`B = 200` veces** bajo la hipótesis nula de cero poder predictivo real.

### B) Prueba de Clark–West y por qué `Ridge OLS` falló (`20%` falsos positivos) mientras `Huber` calibró (`7%`)
* **Qué mide Clark–West:** cuando comparas un modelo predictivo contra un benchmark anidado (predecir cero), el error cuadrático medio (MSE) del modelo complejo tiene un sesgo por varianza de estimación; Clark–West ajusta el diferencial sumando el término $(\hat{y}_t)^2$:
  $$f_t = (y_t - 0)^2 - \left[(y_t - \hat{y}_t)^2 - \hat{y}_t^2\right] = 2 y_t \hat{y}_t$$
* **Por qué falló OLS (`40/200 = 20%`):** OLS minimiza errores al cuadrado, así que un puñado de retornos extremos (*colas pesadas*) y la deriva alcista del mercado dominan los coeficientes y disparan falsos positivos.
* **Por qué funcionó Huber (`14/200 = 7%` dentro de `[2%, 9%]`):** la pérdida de Huber es cuadrática cerca de cero pero **lineal en las colas**, limitando la influencia de *outliers* — exactamente la misma intuición de gestión de colas que en **CVaR**!

### C) Por qué el `MDIC = 0.0576` y la economía impiden operar rotación semanal
* Con $N_{\text{cortes}} = 51$ orígenes OOS no solapados de 5 días, la desviación estándar empírica del IC nulo resultó $\text{SD}_{\text{nula}} = 0.02318$.
* Para distinguir señal de ruido con $\alpha = 5\%$ (1 cola, $z = 1.645$) y $80\%$ de potencia ($z = 0.842$):
  $$\text{MDIC} = (1.645 + 0.842) \times 0.02318 \approx 0.0576$$
* **Cierre económico (Fundamental Law of Active Management):** incluso si ampliaras a 8 años (bajando MDIC a `~0.023`), un IC real semanal de `0.03` con dispersión transversal $\sigma_{5d} \approx 3.5\%$ y selección del quintil superior ($z \approx 1.4$) genera $\approx 0.03 \times 3.5\% \times 1.4 \approx 15\text{ bps/semana}$ brutos — insuficiente frente a `~34 bps` de round-trip en Local (`23 bps` comisión+IVA + `11 bps` spread) y totalmente inviable frente a `~180+ bps` en SIC.

---

## 3. Puente directo con tu tesis de **CVaR** (oro para entrevistas de Riesgos / Banca)

> *"Tanto en mi tesis de **CVaR** como en este proyecto aprendí que el peligro en finanzas nunca está en el promedio, sino en las **colas**: en retornos extremos (donde OLS falla al 20% y Huber/CVaR protegen) y en eventos de iliquidez (donde el spread del SIC salta de 159 a 451 bps y en 27% de los casos ni siquiera hay contraparte). Por eso diseñé el sistema para medir primero el riesgo de cola y los costos reales antes de aprobar cualquier modelo."*

---

## 4. Higiene obligatoria si subes una versión pública a GitHub
* **SÍ subir:** código fuente limpio (`src/`, `tests/`), fixtures sintéticos, resultados agregados (`artifacts/*.json`, `RESUMEN_EJECUTIVO_PORTAFOLIO.md`) y las 3 gráficas (`*.png`).
* **NO subir nunca:** `market_data_raw.csv` (RAW de Actinver), capturas crudas de SiBolsa (`runs/captures_*/raw/`), nombres/alias de otros participantes del torneo ni archivos descargados de proveedores como EODHD.
