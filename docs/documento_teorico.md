# CREDIT RISK ANALYTICS
## Análisis estadístico y modelación de la probabilidad de incumplimiento crediticio

**Trabajo de investigación y aplicación práctica**  
**Área:** Finanzas y riesgo crediticio  
**Herramientas:** Python, SQL y SQLite  
**Autora:** Diana Berenice Jeronimo Douglas  
**Asignatura:** Cálculo Actuarial I  
**Docente:** Emiliano Guillén Medina  
**Institución:** Universidad Michoacana de San Nicolás de Hidalgo (UMSNH)  
**Fecha:** Diciembre de 2026

---

## Índice
1. Introducción
2. Planteamiento del problema
3. Justificación
4. Objetivos
5. Marco teórico
6. Fuente y descripción de los datos
7. Metodología
8. Desarrollo computacional
9. Evaluación e interpretación
10. Aplicación financiera: pérdida esperada
11. Limitaciones y uso responsable
12. Conclusiones
13. Referencias

## 1. Introducción
El crédito es una actividad central del sistema financiero, pero también implica la posibilidad de que una persona o empresa no cumpla con sus obligaciones en los términos acordados. Para una institución financiera, anticipar ese comportamiento es importante porque permite estudiar la calidad de una cartera, establecer prioridades de seguimiento y estimar posibles pérdidas.

El riesgo de crédito puede analizarse mediante herramientas estadísticas y computacionales. En este trabajo se desarrolla un ejercicio de clasificación binaria cuyo propósito es estimar la probabilidad de que un cliente incumpla el pago del siguiente mes. Se utiliza una base de datos de investigación del UCI Machine Learning Repository, se organiza mediante SQL y se construye un modelo de regresión logística con Python.

El proyecto integra tres componentes: gestión estructurada de datos, modelación probabilística y evaluación del desempeño. Se busca que el procedimiento sea reproducible y que las conclusiones distingan entre resultados estadísticos y decisiones financieras.

## 2. Planteamiento del problema
Una cartera de tarjetas de crédito contiene clientes con comportamientos de pago distintos. Algunos realizan sus pagos oportunamente, mientras que otros presentan retrasos, saldos elevados o pagos parciales. Revisar manualmente cada registro puede ser complejo cuando el número de clientes es grande.

La pregunta que guía este ejercicio es: **¿en qué medida el historial reciente de pagos, los saldos facturados y los pagos realizados permiten estimar la probabilidad de incumplimiento del siguiente mes?**

El problema se aborda como una tarea de clasificación supervisada. La variable respuesta identifica si se observó o no incumplimiento en el periodo objetivo. El modelo aprende relaciones estadísticas entre las variables explicativas y esa respuesta.

## 3. Justificación
La estimación de probabilidad de incumplimiento (Probability of Default, PD) es un componente importante del análisis de riesgo crediticio. A diferencia de una clasificación que solamente devuelve “incumple” o “no incumple”, una probabilidad conserva información sobre el nivel relativo de riesgo y permite ordenar los casos para su análisis.

El uso de SQL facilita almacenar, consultar y resumir los registros. Python permite automatizar la limpieza, el análisis exploratorio, el ajuste del modelo y la generación de indicadores. La combinación de ambas herramientas representa un flujo de trabajo habitual en análisis de datos financieros.

El ejercicio tiene valor formativo porque conecta probabilidad, estadística, programación y conceptos de riesgo. No pretende construir un sistema bancario listo para producción.

## 4. Objetivos

### Objetivo general
Desarrollar un flujo reproducible de análisis de riesgo crediticio que utilice SQL para gestionar información y Python para estimar y evaluar la probabilidad de incumplimiento mediante regresión logística.

### Objetivos específicos
- Describir la fuente, las variables y la distribución de la variable objetivo.
- Construir una base SQLite que permita consultar los registros mediante SQL.
- Analizar la relación entre el historial de pagos y el incumplimiento.
- Ajustar un modelo de regresión logística para estimar probabilidades.
- Evaluar el modelo con métricas adecuadas para una clasificación desbalanceada.
- Ilustrar el cálculo de pérdida esperada mediante PD, LGD y EAD, explicitando los supuestos.

## 5. Marco teórico

### 5.1 Riesgo de crédito
El riesgo de crédito es la posibilidad de sufrir una pérdida porque un deudor no cumple sus obligaciones. En el análisis cuantitativo se suelen distinguir componentes como la probabilidad de incumplimiento, la exposición al momento del incumplimiento y la severidad de la pérdida.

### 5.2 Probabilidad de incumplimiento (PD)
La PD representa la probabilidad de que ocurra el evento de incumplimiento en un horizonte definido. En este trabajo el horizonte es el pago del mes siguiente, de acuerdo con la definición de la variable objetivo de la base UCI. No debe confundirse con una probabilidad de incumplimiento anual ni con una PD regulatoria.

### 5.3 Regresión logística
Sea \(Y_i\) una variable binaria, donde 1 representa incumplimiento y 0 ausencia de incumplimiento. La regresión logística modela:

\[
P(Y_i=1\mid X_i)=\frac{1}{1+\exp(-z_i)},
\qquad
z_i=\beta_0+\sum_{j=1}^{k}\beta_jX_{ij}.
\]

La función logística restringe el resultado al intervalo (0,1). Los parámetros se estiman habitualmente por máxima verosimilitud. Los coeficientes describen cambios en el logaritmo de las razones de momios (log-odds), manteniendo constantes las demás variables. La interpretación requiere considerar la escala y codificación de cada predictor.

### 5.4 Evaluación de clasificación
La matriz de confusión separa verdaderos positivos, falsos positivos, verdaderos negativos y falsos negativos. A partir de ella se calculan:

\[
Precision=\frac{VP}{VP+FP},\qquad
Recall=\frac{VP}{VP+FN},
\]

\[
F1=2\frac{Precision\cdot Recall}{Precision+Recall}.
\]

La curva ROC representa la tasa de verdaderos positivos frente a la tasa de falsos positivos para distintos umbrales. El área bajo la curva (ROC-AUC) mide la capacidad de ordenamiento del modelo. El Brier score calcula el promedio de los errores cuadráticos entre probabilidades estimadas y resultados observados.

### 5.5 Pérdida esperada
Una expresión utilizada en el análisis de riesgo es:

\[
EL=PD\times LGD\times EAD,
\]

donde EL es pérdida esperada, LGD es la proporción de pérdida cuando ocurre el incumplimiento y EAD es la exposición al momento del incumplimiento. En este proyecto LGD se establece en 45% como supuesto ilustrativo y EAD se aproxima mediante el límite de crédito registrado. Debido a esta aproximación, el cálculo no constituye una estimación contable ni una medida de exposición real.

## 6. Fuente y descripción de los datos
Se emplea el conjunto **Default of Credit Card Clients**, elaborado por I-Cheng Yeh y alojado en UCI Machine Learning Repository. UCI reporta 30,000 observaciones y 23 variables explicativas. La información corresponde a clientes de tarjetas de crédito de Taiwán y contiene historial de pagos de abril a septiembre de 2005. La variable objetivo indica incumplimiento de pago del siguiente mes.

Entre las variables se encuentran el límite de crédito, el historial mensual de retrasos, los importes facturados y los pagos realizados. Los importes están expresados en dólares taiwaneses (NTD). La base cuenta con licencia CC BY 4.0, de acuerdo con la ficha de UCI.

Para el modelo se utilizan variables de comportamiento y exposición crediticia. Se excluyen directamente sexo, edad, educación y estado civil. Esta decisión no elimina la posibilidad de sesgo indirecto, ya que otras variables podrían estar correlacionadas con atributos sensibles.

## 7. Metodología
El procedimiento de la versión actual se organiza en siete etapas:

1. **Adquisición:** descargar el conjunto desde UCI mediante el paquete `ucimlrepo`.
2. **Preparación:** integrar predictores y variable objetivo, normalizar nombres de columnas y conservar los valores originales.
3. **Gestión SQL:** cargar la tabla `credit_clients` en SQLite y ejecutar consultas de conteo, tasas y agrupaciones.
4. **Separación de datos:** reservar 25 % de las observaciones para prueba. Del 75 % restante, separar 20 % para validación. El resultado equivale a 18,000 registros para entrenamiento (60 %), 4,500 para validación (15 %) y 7,500 para prueba (25 %), mediante muestreo estratificado y semilla fija (`random_state = 42`).
5. **Preparación y modelación:** imputar valores faltantes con la mediana, estandarizar variables numéricas y ajustar una regresión logística con los datos de entrenamiento.
6. **Selección del umbral:** evaluar distintos umbrales sobre el conjunto de validación y seleccionar el que maximiza F1. El umbral elegido fue 0.29, con F1 de validación de 0.5169. El conjunto de prueba no interviene en esta selección.
7. **Evaluación final:** aplicar el modelo y el umbral seleccionado al conjunto de prueba, que permanece reservado para estimar el desempeño final. Calcular precisión, recall, F1, especificidad, ROC-AUC y Brier Score; generar matriz de confusión, curva ROC, curva precisión-recall y diagnóstico de calibración.

El modelo de esta ejecución se ajustó con los 18,000 registros de entrenamiento; no se reentrenó posteriormente con la combinación de entrenamiento y validación. Por ello, el tamaño efectivo utilizado para ajustar los coeficientes corresponde al 60 % del conjunto total.

## 8. Desarrollo computacional
La implementación se divide en tres scripts:

- `01_download_data.py`: consulta UCI, descarga y guarda el conjunto en CSV.
- `02_build_database.py`: importa el archivo limpio a SQLite y crea índices.
- `03_train_model.py`: consulta la base, realiza las particiones, entrena el pipeline, selecciona el umbral con validación y exporta métricas, predicciones y gráficas.

Las rutas relativas se calculan a partir de la ubicación del propio script, de modo que el proyecto no depende de una carpeta específica del equipo. Las consultas SQL se encuentran en `sql/analysis_queries.sql` e incluyen tasa general de incumplimiento, segmentación por quintiles del límite de crédito, análisis del estado de pago y comparación de promedios entre clases.

## 9. Evaluación e interpretación de resultados
La ejecución más reciente utilizó 18,000 registros para entrenamiento, 4,500 para validación y 7,500 para prueba. La tasa general observada de incumplimiento fue 22.12 %. El umbral de clasificación se seleccionó maximizando F1 en validación; el valor elegido fue 0.29, con F1 de validación de 0.5169.

| Indicador | Resultado en prueba |
|---|---:|
| Accuracy | 0.7952 (79.52 %) |
| Precisión | 0.5426 (54.26 %) |
| Recall | 0.4720 (47.20 %) |
| F1 | 0.5048 |
| Especificidad | 0.8870 (88.70 %) |
| ROC-AUC | 0.7142 |
| Brier Score | 0.1460 |

La matriz de confusión en el conjunto de prueba fue la siguiente:

| | Predicho: no incumple | Predicho: incumple |
|---|---:|---:|
| **Real: no incumple** | VN = 5,181 | FP = 660 |
| **Real: incumple** | FN = 876 | VP = 783 |

La precisión de 54.26 % indica que, entre los clientes clasificados como posibles incumplidores, poco más de la mitad presentó incumplimiento observado. El recall de 47.20 % indica que el modelo identificó cerca de 47 de cada 100 incumplimientos del conjunto de prueba. La especificidad de 88.70 % refleja una identificación relativamente alta de los casos sin incumplimiento. F1 resume el equilibrio entre precisión y recall.

El ROC-AUC de 0.7142 indica una capacidad de ordenamiento moderada: el modelo distingue parcialmente entre las dos clases a través de diferentes umbrales. No significa que las probabilidades estimadas estén calibradas. El Brier Score de 0.1460 complementa la evaluación al medir el error cuadrático de las probabilidades.

Los resultados de esta ejecución no deben compararse de forma directa con la primera versión como si el cambio se debiera únicamente al umbral: también cambió el esquema de partición y, por tanto, el número de observaciones usado para ajustar el modelo.

## 10. Diagnóstico de calibración
La calibración se examinó con las predicciones del conjunto de prueba, agrupando las 7,500 observaciones en diez grupos de igual tamaño, ordenados por PD estimada. Para cada grupo se calculó la PD media y la proporción observada de incumplimientos. Este análisis es diagnóstico: no se utilizó para volver a entrenar ni recalibrar el modelo.

| Grupo | n | PD media estimada | Incumplimiento observado |
|---:|---:|---:|---:|
| 1 | 750 | 4.28 % | 13.60 % |
| 2 | 750 | 8.34 % | 10.00 % |
| 3 | 750 | 11.54 % | 14.93 % |
| 4 | 750 | 14.88 % | 15.60 % |
| 5 | 750 | 18.44 % | 11.20 % |
| 6 | 750 | 21.08 % | 12.93 % |
| 7 | 750 | 23.02 % | 13.33 % |
| 8 | 750 | 25.63 % | 22.93 % |
| 9 | 750 | 36.58 % | 38.40 % |
| 10 | 750 | 59.62 % | 68.27 % |

La PD media global estimada fue 22.34 %, mientras que la tasa observada de incumplimiento fue 22.12 %. Aunque ambas cifras son cercanas en términos agregados, la coincidencia global no garantiza calibración adecuada en cada segmento.

En el grupo de menor PD, el promedio estimado fue 4.28 %, frente a 13.60 % observado, lo que muestra subestimación. En varios grupos intermedios el modelo sobreestimó la frecuencia observada; por ejemplo, en el sexto grupo estimó 21.08 % y se observó 12.93 %. En el grupo de mayor PD estimó 59.62 %, frente a 68.27 % observado, nuevamente con subestimación. Por tanto, la calibración presenta desviaciones locales y debe considerarse mejorable.

El Brier Score de 0.1460 debe interpretarse junto con la curva y la tabla de calibración. No existe un umbral universal que permita declarar este valor como bueno o malo sin compararlo con una referencia pertinente y con el contexto de aplicación.

## 11. Aplicación financiera: pérdida esperada
Para ilustrar una aplicación financiera se calcula una pérdida esperada simplificada:

\[
EL_i=PD_i\times 0.45\times EAD_i.
\]

El 45 % de LGD es un supuesto didáctico y no un parámetro observado en la base. EAD se aproxima con el límite de crédito, debido a que no se dispone en este ejercicio de una medida directa de exposición utilizada al momento del incumplimiento. Los resultados se guardan en `outputs/expected_loss_scenario.json` y se expresan en NTD.

Este escenario sirve para mostrar cómo una probabilidad estimada puede conectarse con un cálculo de riesgo económico. No debe utilizarse como provisión, capital regulatorio, precio de crédito ni recomendación de otorgamiento. Además, las desviaciones de calibración observadas implican que la PD debe interpretarse con cautela en cualquier cálculo derivado.

## 12. Limitaciones y uso responsable
La base es histórica y geográficamente específica: corresponde a clientes de tarjetas de crédito de Taiwán y a información de 2005. No representa a clientes mexicanos ni al entorno actual. La partición aleatoria no sustituye una validación temporal; tampoco se realiza validación externa, análisis de estabilidad ni evaluación completa de equidad entre grupos.

La exclusión de variables demográficas directas es una decisión prudencial de este ejercicio, pero no prueba que el modelo sea justo. Las variables financieras pueden contener patrones históricos y funcionar como proxies. Antes de cualquier uso real se requerirían revisión legal, evaluación de sesgo, documentación de variables, validación independiente, calibración con datos pertinentes, monitoreo y aprobación institucional.

La calibración aquí presentada es una evaluación descriptiva sobre el conjunto de prueba, no una recalibración formal ni una validación regulatoria. Tampoco se ha demostrado que el umbral 0.29 sea económicamente óptimo: se eligió por maximizar F1 en validación, sin incorporar costos diferenciados de falsos positivos y falsos negativos.

## 13. Conclusiones
El proyecto muestra cómo estructurar un análisis de riesgo crediticio con herramientas accesibles. SQL permite almacenar y consultar de manera ordenada una cartera de registros, mientras que Python facilita preparar variables, entrenar un modelo probabilístico y evaluar sus resultados.

La regresión logística ofrece una primera aproximación interpretable para estimar la probabilidad de incumplimiento. En la versión actual se separaron los datos en entrenamiento, validación y prueba; el umbral 0.29 se seleccionó mediante F1 en validación y se evaluó posteriormente en un conjunto de prueba independiente. En prueba se obtuvo accuracy de 79.52 %, precisión de 54.26 %, recall de 47.20 %, F1 de 0.5048 y ROC-AUC de 0.7142.

El diagnóstico de calibración mostró que la PD media global estimada es cercana a la tasa observada, pero existen diferencias relevantes entre grupos de riesgo. Esto confirma que la capacidad de ordenar clientes y la confiabilidad de las probabilidades son propiedades distintas. La relación \(EL=PD\times LGD\times EAD\) conecta la modelación estadística con una medida económica, pero sus resultados dependen de supuestos simplificadores.

En conjunto, el ejercicio tiene alcance académico y no constituye un sistema para decisiones crediticias reales. Su principal aprendizaje es que un modelo financiero no depende solamente del algoritmo: requiere datos pertinentes, trazabilidad, separación correcta de entrenamiento y evaluación, análisis de calibración e interpretación responsable.

## 14. Referencias
- Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). Wiley.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer. https://www.statlearning.com/
- Scikit-learn developers. (s. f.). *LogisticRegression*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Python Software Foundation. (s. f.). *sqlite3 — DB-API 2.0 interface for SQLite databases*. https://docs.python.org/3/library/sqlite3.html
- UCI Machine Learning Repository. (s. f.). *Default of Credit Card Clients*. https://archive.ics.uci.edu/dataset/350/default
