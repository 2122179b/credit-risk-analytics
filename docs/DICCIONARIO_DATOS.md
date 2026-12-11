# Diccionario resumido de variables

| Variable | Descripción |
|---|---|
| `client_id` | Identificador del registro |
| `credit_limit_ntd` | Límite de crédito, NTD |
| `pay_status_*` | Estado de pago mensual según codificación UCI |
| `bill_*_ntd` | Importe facturado mensual, NTD |
| `payment_*_ntd` | Importe pagado mensual, NTD |
| `default_next_month` | Variable objetivo: 1 incumple, 0 no incumple |

La ficha UCI también describe `sex`, `education`, `marriage` y `age`. Se conservan en la tabla de datos para trazabilidad, pero no se utilizan como predictores en el modelo principal. Consultar la ficha original para la codificación completa y el orden de los meses.
