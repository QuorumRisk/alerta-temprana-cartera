# Quórum Risk. Riesgo de incumplimiento en una cartera de tarjetas

Caso técnico con datos públicos de UCI (*Default of Credit Card Clients*, Taiwán, 2005). No contiene información de clientes. Responde dos preguntas que aparecen en cualquier cartera de crédito:

1. **Cartera completa.** ¿Cómo ordenar las 30.000 cuentas por su riesgo de incumplir el mes siguiente?
2. **Alerta preventiva.** Entre las 23.182 cuentas que hoy no registran atraso, ¿cuáles conviene vigilar antes de que caigan?

## Resultados en la muestra de prueba

| | Cartera completa | Alerta preventiva |
| --- | ---: | ---: |
| Cuentas evaluadas en prueba | 7.500 | 5.796 |
| Tasa de incumplimiento | 22,1 % | 13,8 % |
| ROC AUC | **0,78** (IC 95 %: 0,77 a 0,79) | 0,68 |
| KS | **0,43** (IC 95 %: 0,40 a 0,45) | 0,26 |
| Incumplimiento en el decil de mayor riesgo | **69,9 %**, 3,2 veces el promedio | 33,8 %, 2,4 veces el promedio |
| Incumplimientos capturados al revisar el 20 % de las cuentas | **51,2 %** | 38,8 % |

En la cartera completa, el 5 % de cuentas con mayor riesgo incumple en un 77,6 % de los casos. Los diez deciles quedan ordenados de mayor a menor riesgo, sin cruces: del 69,9 % en el primero al 3,7 % en el último, una separación de 19 veces.

![Incumplimiento observado por decil de riesgo](reports/cartera_completa/figuras/deciles.png)

| Decil | Cuentas | Incumplen | Probabilidad media estimada | Captura acumulada |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 750 | 69,9 % | 69,3 % | 31,6 % |
| 2 | 750 | 43,3 % | 44,5 % | 51,2 % |
| 3 | 750 | 25,7 % | 27,6 % | 62,8 % |
| 4 | 750 | 18,9 % | 19,6 % | 71,4 % |
| 5 | 750 | 16,9 % | 16,0 % | 79,0 % |
| 6 | 750 | 15,9 % | 13,6 % | 86,2 % |
| 7 | 750 | 11,3 % | 11,3 % | 91,3 % |
| 8 | 750 | 8,3 % | 8,9 % | 95,1 % |
| 9 | 750 | 7,2 % | 6,8 % | 98,3 % |
| 10 | 750 | 3,7 % | 4,8 % | 100,0 % |

La probabilidad estimada acompaña a la tasa observada decil por decil (Brier 0,135). Eso permite usar el puntaje no solo para ordenar, sino para fijar cupos, provisiones o intensidad de gestión con probabilidades que se pueden defender.

## Qué aporta el modelo frente a una regla experta

Una regla razonable sin Machine Learning ordena por el atraso de este mes, luego por el peor atraso de los últimos seis y, en empate, por utilización. En el 10 % de mayor riesgo, esa regla y el modelo coinciden: las cuentas con varios meses de atraso son evidentes para ambos. La diferencia está en el resto de la cartera. Revisando el 20 % de las cuentas, el modelo captura el 51,2 % de los incumplimientos y la regla el 47,7 %; además, donde la regla solo puede ordenar por utilización, el modelo usa todo el historial de pagos y entrega una probabilidad calibrada para cada cuenta.

![Curva de captura acumulada](reports/cartera_completa/figuras/captura.png)

En la alerta preventiva, donde ninguna cuenta tiene atraso actual, la mejor regla sencilla captura el 35,7 % de los incumplimientos al revisar el 20 % de las cuentas y la combinación de modelos el 38,8 %. Es la pregunta más difícil del caso y la más útil para un equipo de cartera: anticipar al cliente antes del primer atraso.

## Cómo lo construimos

**Datos y evento.** La unidad es la cuenta. El historial va de abril a septiembre de 2005 y el evento es la etiqueta de UCI `default payment next month = 1`. La alerta preventiva excluye las cuentas con `PAY_0 > 0`. Las decisiones de definición están en [docs/DEFINICION_TARGET.md](docs/DEFINICION_TARGET.md).

**Variables.** Para la cartera completa usamos 49 variables: 25 indicadores de comportamiento (severidad, frecuencia, recencia y tendencia de la mora; utilización, máximos y volatilidad del saldo; razones y tendencia de los pagos), los seis estados mensuales de pago, saldos y pagos sobre el cupo, y pagos sobre el saldo del mes anterior. Las variables demográficas (sexo, edad, educación y estado civil) quedan fuera a propósito. El detalle está en [docs/FEATURE_ENGINEERING.md](docs/FEATURE_ENGINEERING.md).

**Modelo.** Un gradient boosting con parada temprana, elegido entre 16 configuraciones por AUC out-of-fold en cuatro folds estratificados. El modelo final promedia los cuatro modelos de esos folds y los combina con una regresión logística; el peso de la combinación (0,9 para el gradient boosting) también se eligió con predicciones out-of-fold.

**Validación.** Reservamos el 25 % de las cuentas de forma estratificada, con semilla 42, antes de mirar cualquier resultado. La muestra de prueba no participó en la elección de variables, hiperparámetros ni pesos. Los intervalos al 95 % salen de 500 remuestreos bootstrap de la prueba. El procedimiento completo está en [docs/VALIDACION.md](docs/VALIDACION.md).

## Antes de llevarlo a producción

Este dataset tiene un solo corte en el tiempo. Con datos de una empresa, lo siguiente es validar fuera del tiempo con cosechas posteriores, revisar la estabilidad de las variables (PSI) y la calibración por segmento, y traducir el orden de riesgo en una política de gestión con costos de contacto. Un puntaje de riesgo ordena a quién mirar primero; medir cuánto cambia el resultado una gestión requiere un diseño experimental.

## Organización del repositorio

- `run_cartera_completa.py`: referencia de cartera completa. Resultados en `reports/cartera_completa/`.
- `run_demo.py`: alerta preventiva con tres candidatos (gradient boosting orientado a precisión, regresión logística orientada a recall y su combinación) y dos reglas sin ML. Resultados en `reports/`.
- `src/data/`: descarga verificada de la fuente y definición de la cohorte.
- `src/features/`: los 25 indicadores de comportamiento.
- `src/models/` y `src/benchmark/`: modelos y configuración.
- `src/evaluacion/`: métricas, tablas por decil, gráficos e informes.
- `docs/`: definición del evento, variables, validación y entorno.
- `tests/`: pruebas sin red.

La carpeta `data/` solo guarda la descarga local y está ignorada por Git.

## Reproducir

```bash
git clone https://github.com/QuorumRisk/alerta-temprana-cartera.git
cd alerta-temprana-cartera
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_cartera_completa.py
python run_demo.py
python -m unittest discover -s tests -v
```

La primera ejecución descarga el ZIP oficial de UCI y comprueba su SHA-256 antes de usarlo. Las versiones de cada entorno están en [docs/ENTORNO.md](docs/ENTORNO.md) y en los `metricas.json` de cada carpeta de resultados.

## Fuente y licencia

I-Cheng Yeh (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository. DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). [Ficha oficial](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

Los datos tienen licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Los citamos y no los redistribuimos; la licencia se refiere al dataset, no al código.

Contacto: [contacto@quorumrisk.co](mailto:contacto@quorumrisk.co) · [quorumrisk.co](https://quorumrisk.co)
