# Notas metodológicas

## Partición y prevención de fuga de información

Se reserva primero el 25% de los registros para prueba. El 75% restante se divide en 80% entrenamiento y 20% validación, equivalentes al 60% y 15% del total. Ambas divisiones son estratificadas y usan `random_state=42`. El pipeline de imputación y estandarización se ajusta únicamente con entrenamiento.

## Selección del umbral

Se evalúan umbrales entre 0.10 y 0.60, con paso de 0.01, sobre validación. Se maximiza F1; ante empate se selecciona el umbral mayor. El valor obtenido fue 0.29. El conjunto de prueba no interviene en esta selección.

## Evaluación

El conjunto de prueba contiene 7,500 registros. Resultados: accuracy 0.7952; precision 0.5426; recall 0.4720; F1 0.5048; especificidad 0.8870; ROC-AUC 0.7142; Brier 0.1460. Matriz: TN=5,181; FP=660; FN=876; TP=783.

## Calibración

La PD media estimada en test es cercana a la frecuencia observada global, pero la comparación por grupos muestra desviaciones entre probabilidades estimadas y tasas observadas. La calibración debe considerarse mejorable. El Brier score resume el error probabilístico, pero no sustituye una evaluación de calibración por segmentos.

## Pérdida esperada

Se calcula `EL_i = PD_i × LGD × EAD_i`, con LGD=0.45 y `credit_limit_ntd` como proxy de EAD. El resultado agregado es ilustrativo. El límite de crédito no necesariamente equivale a exposición efectiva al incumplimiento y la PD no está calibrada para uso de cartera.

## Restricciones

Datos históricos de Taiwán (2005), validación aleatoria no temporal, discriminación moderada y calibración mejorable. No utilizar para decisiones reales.
