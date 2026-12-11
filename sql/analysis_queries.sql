-- 1. Tamaño de la base y tasa global de incumplimiento
SELECT COUNT(*) AS total_clients,
       SUM(default_next_month) AS defaults,
       ROUND(AVG(default_next_month) * 100, 2) AS default_rate_pct
FROM credit_clients;

-- 2. Tasa de incumplimiento por quintiles de límite de crédito
WITH ranked AS (
    SELECT credit_limit_ntd, default_next_month,
           NTILE(5) OVER (ORDER BY credit_limit_ntd) AS credit_limit_group
    FROM credit_clients
)
SELECT credit_limit_group,
       COUNT(*) AS clients,
       ROUND(AVG(credit_limit_ntd), 0) AS avg_credit_limit_ntd,
       ROUND(AVG(default_next_month) * 100, 2) AS default_rate_pct
FROM ranked
GROUP BY credit_limit_group
ORDER BY credit_limit_group;

-- 3. Incumplimiento según retraso reportado en septiembre
SELECT pay_status_sep,
       COUNT(*) AS clients,
       ROUND(AVG(default_next_month) * 100, 2) AS default_rate_pct
FROM credit_clients
GROUP BY pay_status_sep
ORDER BY pay_status_sep;

-- 4. Exposición y pago promedio según incumplimiento
SELECT default_next_month,
       COUNT(*) AS clients,
       ROUND(AVG(credit_limit_ntd), 2) AS avg_credit_limit_ntd,
       ROUND(AVG(bill_sep_ntd), 2) AS avg_bill_sep_ntd,
       ROUND(AVG(payment_sep_ntd), 2) AS avg_payment_sep_ntd
FROM credit_clients
GROUP BY default_next_month;

-- 5. Revisión de duplicados en el identificador
SELECT client_id, COUNT(*) AS repetitions
FROM credit_clients
GROUP BY client_id
HAVING COUNT(*) > 1;
