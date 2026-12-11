# Derivaciones y recálculo independiente (`reto-quant-v2`)

Documento de referencia matemática para reconstruir desde cero (en Excel, pandas o papel) las tres cifras ancla y las pruebas estadísticas centrales del proyecto.

---

## 1. Verificación reproducible y fórmulas de las cifras ancla

El comando siguiente contrasta las cifras selladas, la fórmula analítica del `MDIC`, el replay sintético de 16 escenarios y el resumen del backtest VaR/CVaR:

```powershell
python -B scripts/reproduce_showcase.py
```

| Cifra ancla | Valor observado | Fórmula | Lectura práctica |
|---|---|---|---|
| **Spread mediano SIC** | **`158.67 bps`** (`p75 = 374.4`, `p90 = 450.7`, `n = 55` bilaterales) | $\text{spread}_{\text{bps}} = \frac{\text{Ask} - \text{Bid}}{(\text{Ask}+\text{Bid})/2} \times 10{,}000$ | El costo mediano de spread ida y vuelta en SIC ronda `1.6%` y alcanza `3.7%–4.5%` en el cuartil y decil menos líquidos. |
| **Punta ausente (Local / SIC)** | **Local `7/59 = 11.86%`** · **SIC `20/75 = 26.67%`** | $\hat{p} = \frac{\text{lecturas sin Bid o sin Ask}}{\text{lecturas totales}}$ (IC Wilson 95%) | En más de 1 de cada 4 lecturas del SIC falta contraparte; reportar solo spreads bilaterales subestima la fricción incondicional. |
| **MDIC (`80%` potencia, $\alpha = 5\%$)** | **`+0.0576`** vs. IC observado **`-0.00715`** (`51` cortes OOS) | $\text{MDIC} = (z_{1-\alpha} + z_{1-\beta}) \cdot \text{SD}_{\text{nula}} \approx (1.6449 + 0.8416) \times 0.02318$ | Con 4 años de historia (`809` sesiones, cortes no solapados de 5 días), la prueba no discrimina señales menores a `≈ 5.8%` de IC. |

---

## 2. Derivación de los tres componentes metodológicos

### A. Permutación por bloques de 5 sesiones
Permutar observaciones individuales al azar rompe la correlación transversal contemporánea entre emisoras (el factor común de mercado del día) y la autocorrelación de corto plazo, estrechando artificialmente la distribución nula e inflando falsos positivos.

Para evitarlo, el bloque E permuta **bloques completos de 5 sesiones** preservando la covarianza entre las `195` emisoras dentro de cada bloque y repitiendo el procedimiento `B = 200` veces bajo la hipótesis nula de cero poder predictivo.

### B. Prueba de Clark–West y diferencia entre `Ridge OLS` y `Ridge + Huber`
Al comparar un predictor $\hat{y}_t$ contra el benchmark anidado $\hat{y}_{0,t} = 0$, el error cuadrático medio (MSE) del modelo con parámetros estimados tiene un sesgo por ruido de estimación. Clark–West ajusta el diferencial de pérdidas sumando $(\hat{y}_t)^2$:

$$f_t = (y_t - 0)^2 - \left[(y_t - \hat{y}_t)^2 - \hat{y}_t^2\right] = 2 y_t \hat{y}_t$$

- **`Ridge OLS` (`40/200 = 20.0%` de falsos positivos):** al minimizar error cuadrático, unos pocos retornos extremos dominan los coeficientes y rompen el control de error tipo I.
- **`Ridge + Huber` (`14/200 = 7.0%`, dentro de la banda pre-registrada `[2%, 9%]`):** la función de pérdida es cuadrática cerca de cero pero lineal en las colas, acotando la influencia de *outliers* con el mismo principio de control de colas que motiva el uso de CVaR.

### C. Potencia estadística (`MDIC`) y orden de magnitud económico
Con `51` orígenes OOS no solapados de 5 días, la desviación estándar empírica del IC bajo la nula resultó $\text{SD}_{\text{nula}} = 0.02318$. Para $\alpha = 5\%$ unilateral ($z_{0.95} = 1.6449$) y potencia $80\%$ ($z_{0.80} = 0.8416$):

$$\text{MDIC} = (1.6449 + 0.8416) \times 0.02318 = 0.0576$$

Como referencia de orden de magnitud (no resultado empírico), incluso si una muestra de 8 años redujera el `MDIC` hacia `≈ 0.023`, una señal real con `IC ≈ 0.03`, dispersión transversal semanal $\sigma_{5d} \approx 3.5\%$ y selección del quintil superior ($z \approx 1.4$) implicaría un alfa bruto cercano a `15 bps/semana`, por debajo de `≈ 34 bps` de round-trip en BMV Local (`23.2 bps` de comisión+IVA más `10.9 bps` de spread mediano) y muy por debajo de `≈ 180+ bps` en SIC.

---

## 3. Alcance de archivos en el repositorio público
- **Incluido:** código fuente (`src/`, `tests/`), fixtures sintéticos, resultados agregados (`artifacts/*.json`), estudios de caso (`case_studies/`) y gráficas (`figures/*.png`).
- **Excluido deliberadamente:** datos crudos propietarios del concurso (`market_data_raw.csv`), capturas crudas de SiBolsa, identificadores o alias de terceros y archivos descargados de proveedores comerciales.
