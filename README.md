# CREDIT RISK ANALYTICS

**Estimación de la probabilidad de incumplimiento (Probability of Default, PD)** mediante Python, SQL y regresión logística.

Proyecto académico reproducible basado en el conjunto **Default of Credit Card Clients** del [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Integra adquisición y preparación de datos, almacenamiento relacional en SQLite, análisis exploratorio, clasificación binaria y un escenario ilustrativo de pérdida esperada.

> **Alcance:** ejercicio académico y de portafolio. No es un modelo aprobado, calibrado ni validado para originación, cobranza, provisiones o decisiones crediticias reales.

---

## Resumen del proyecto

| Elemento | Descripción |
|---|---|
| Problema | Clasificación binaria de incumplimiento crediticio |
| Variable objetivo | `default_payment_next_month` |
| Modelo | Regresión logística |
| Lenguajes y herramientas | Python, SQL, SQLite, scikit-learn |
| Observaciones | 30,000 |
| Partición | 60% entrenamiento, 15% validación, 25% prueba |
| Umbral seleccionado | 0.29, mediante F1 en validación |

## Resultados principales

El modelo se ajustó únicamente con el conjunto de entrenamiento. El umbral de clasificación se seleccionó en validación maximizando F1; el conjunto de prueba se mantuvo reservado para la evaluación final.

| Indicador en test | Resultado |
|---|---:|
| Umbral seleccionado en validación | **0.29** |
| Accuracy | 79.52% |
| Precision | 54.26% |
| Recall / sensibilidad | 47.20% |
| F1-score | 50.48% |
| Especificidad | 88.70% |
| ROC-AUC | 0.7142 |
| Brier score | 0.1460 |

### Matriz de confusión

Filas: clase real. Columnas: clase predicha.

|  | Predicción 0 | Predicción 1 |
|---|---:|---:|
| Real 0 | 5,181 | 660 |
| Real 1 | 876 | 783 |

El ROC-AUC indica capacidad de discriminación moderada. El recall muestra que el umbral elegido detecta el 47.20% de los incumplimientos del conjunto de prueba; por tanto, una parte relevante no se identifica. El Brier score y el diagnóstico por grupos de PD indican que la calibración es mejorable: la cercanía entre la PD media y la tasa observada global no implica calibración adecuada en todos los segmentos.

## Visualización de resultados

### Matriz de confusión

![Matriz de confusión del modelo](figures/matriz_confusion.png)

### Curva ROC

![Curva ROC del modelo](figures/curva_roc.png)

### Distribución de la probabilidad estimada de incumplimiento

![Distribución de PD estimada](figures/distribucion_pd.png)

### Diagnóstico de calibración

![Curva de calibración de PD](figures/curva_calibracion_pd.png)

## Escenario ilustrativo de pérdida esperada

Se utilizó la expresión:

\[
EL = PD \times LGD \times EAD
\]

Supuestos:
- **LGD:** 45% (supuesto didáctico).
- **EAD:** aproximada mediante `credit_limit_ntd`.
- **PD:** probabilidad estimada por el modelo.

| Indicador | Resultado |
|---|---:|
| Pérdida esperada media estimada | NT$ 12,802.47 por observación del conjunto de prueba |
| Pérdida esperada total estimada | NT$ 96,018,491.62 para las 7,500 observaciones de prueba |

La aproximación de EAD por límite de crédito no equivale necesariamente a la exposición efectiva al incumplimiento. La PD tampoco debe interpretarse como calibrada para una cartera real. Estos importes son exclusivamente didácticos.

## Fuente de datos

- Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository.
- Identificador UCI: **350**.
- DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
- Contexto: clientes de tarjetas de crédito de Taiwán; registros históricos de 2005.
- Los importes están expresados en dólares taiwaneses (NTD), no en pesos mexicanos.

El conjunto se descarga al ejecutar el primer script. Los archivos de datos y la base SQLite no se incluyen en este repositorio para evitar duplicar archivos de varios megabytes; se generan localmente siguiendo las instrucciones.

## Estructura del repositorio

```text
credit-risk-analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── CITATION.cff
├── data/
│   └── README.md
├── docs/
│   ├── documento_teorico.pdf
│   ├── documento_teorico.md
│   ├── NOTAS_METODOLOGICAS.md
│   └── DICCIONARIO_DATOS.md
├── figures/
│   ├── matriz_confusion.png
│   ├── curva_roc.png
│   ├── distribucion_pd.png
│   └── curva_calibracion_pd.png
├── notebooks/
│   └── credit_risk_walkthrough.ipynb
├── outputs/
│   ├── metrics.json
│   ├── expected_loss_scenario.json
│   ├── test_predictions.csv
│   ├── validation_threshold_comparison.csv
│   └── tabla_calibracion_pd.csv
├── sql/
│   ├── schema.sql
│   └── analysis_queries.sql
└── src/
    ├── 01_download_data.py
    ├── 02_build_database.py
    └── 03_train_model.py
```

## Requisitos

- Python 3.10 o superior.
- Conexión a internet para descargar el conjunto UCI.
- Dependencias especificadas en `requirements.txt`.
- SQLite, incluido en la biblioteca estándar de Python.

## Instalación y ejecución

Desde la carpeta raíz del repositorio:

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/01_download_data.py
python src/02_build_database.py
python src/03_train_model.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/01_download_data.py
python src/02_build_database.py
python src/03_train_model.py
```

Los scripts generan los CSV en `data/`, la base `outputs/credit_risk.db`, los resultados tabulares/JSON en `outputs/` y las gráficas en `figures/`. La ejecución de `02_build_database.py` reemplaza la tabla `credit_clients` de la base local si ya existe y crea automáticamente una copia de seguridad con marca de tiempo antes de modificarla.

## Metodología

1. Descarga del conjunto UCI (ID 350) y normalización de nombres de variables.
2. Validación de columnas, identificadores y variable objetivo binaria.
3. Construcción de la tabla SQLite `credit_clients` con llave primaria, restricción del objetivo e índices.
4. Separación estratificada: 60% entrenamiento, 15% validación y 25% prueba.
5. Imputación por mediana y estandarización dentro de un pipeline ajustado únicamente con entrenamiento.
6. Regresión logística con variables de comportamiento: límite de crédito, historial de pagos, saldos facturados y pagos realizados.
7. Selección del umbral en validación mediante búsqueda de F1 en una cuadrícula de 0.10 a 0.60, con incrementos de 0.01. En caso de empate, se elige el umbral mayor.
8. Evaluación final una sola vez en test; cálculo de accuracy, precision, recall, F1, especificidad, ROC-AUC y Brier score.
9. Escenario didáctico de pérdida esperada con LGD de 45% y EAD aproximada por límite de crédito.

Las variables `sex`, `education`, `marriage` y `age` se conservan en la base para análisis y trazabilidad, pero no se usan como predictores del modelo. Esta exclusión no garantiza ausencia de sesgo: variables de comportamiento pueden actuar como proxies.

## Limitaciones y uso responsable

- Los datos son históricos y corresponden a clientes de Taiwán en 2005; no representan el mercado mexicano actual.
- La partición es aleatoria y estratificada, no temporal; no demuestra desempeño en periodos futuros.
- La discriminación es moderada y la calibración es mejorable.
- El umbral optimiza F1 en esta muestra; no representa un umbral económico u operativo universal.
- LGD es un supuesto didáctico y el límite de crédito es solo un proxy de EAD.
- Antes de cualquier uso real se requerirían, entre otros elementos, datos actuales y representativos, validación temporal y externa, calibración, análisis de estabilidad y sesgo, definición de costos, gobierno del modelo y revisión regulatoria.

## Documentación

El documento teórico completo se encuentra en [`docs/documento_teorico.pdf`](docs/documento_teorico.pdf). Las notas metodológicas, el diccionario de datos y las consultas SQL complementan el flujo de trabajo.

## Referencias

- Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
- Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). Wiley.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer. [https://www.statlearning.com/](https://www.statlearning.com/).
- Scikit-learn developers. [LogisticRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).

## Autoría académica

- **Estudiante:** Diana Berenice Jeronimo Douglas.
- **Docente:** Emiliano Guillén Medina.
- **Institución:** Universidad Michoacana de San Nicolás de Hidalgo (UMSNH).

---

Si utilizas este repositorio, cita la fuente original de los datos y conserva las advertencias sobre el alcance académico del modelo.
