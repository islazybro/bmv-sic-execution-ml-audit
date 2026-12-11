# Fricción y ejecución · pre-registro v1.1

Aplicación prospectiva. El holdout del 13 de noviembre de 2026 quedó consumido. Para evaluar se declaran de antemano el último día de entrenamiento, la lista de capturas y la familia completa de contrastes. Todas las fechas de prueba deben ser nuevas, posteriores al holdout consumido. Se mantienen la partición cronológica, las dos granularidades, la especificación de ridge y los pisos de V1.

- Menos de cinco fechas OOS distintas impiden cualquier PASS. Un resultado que de otro modo pasaría se clasifica EXPLORATORY. La escasez de soporte y la cobertura fuera de banda siguen identificadas por separado.
- El intervalo temporal de la reducción pareada de MAE remuestrea fechas completas con reemplazo (2,000 réplicas, semilla 20261115). Requiere dos fechas OOS distintas como mínimo. No se remuestrean emisoras como sustituto de días.
- Cada cobertura y tasa de lado faltante lleva numerador, denominador e intervalo de Wilson bilateral al 95%. Con denominador cero se informa ausencia de estimación. El intervalo binomial es descriptivo debido a la dependencia intradía.
- Se aplica Holm bilateral al 5% a la familia completa de hipótesis OHLC predeclaradas (segmento, estimador, alineación y filtro). Una variante sin contraste conserva su lugar con p=1 para el ajuste y permanece sin resultado. La exploración histórica no autoriza adoptar AR en SIC/MXN.
- La fricción prospectiva por clase informa probabilidad de lado faltante y del evento compuesto (lado faltante o spread amplio), así como cuantiles de spread condicionados a cotización bilateral. Las cotizaciones censuradas permanecen en el denominador.
- La sensibilidad compara la misma exposición congelada de cada estrategia bajo piso, p50, p75 y p90 en cada clase. Usa la mitad del spread completo por lado sobre el nominal negociado. Se conserva el resto de los costos en todos los escenarios.
