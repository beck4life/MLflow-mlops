-- Feature engineering query for Credit Risk default prediction.
-- Joins normalized banking tables and computes key financial risk ratios.
SELECT
    l.loan_id,
    c.customer_id,
    c.age,
    c.annual_income,
    c.credit_score,
    c.employment_years,
    c.existing_debt,
    c.home_ownership,
    c.num_previous_defaults,
    l.loan_amount,
    l.loan_term_months,
    l.interest_rate,
    l.loan_purpose,
    ROUND(c.existing_debt * 1.0 / c.annual_income, 4) AS debt_to_income_ratio,
    ROUND(l.loan_amount * 1.0 / c.annual_income, 4) AS loan_to_income_ratio,
    l.defaulted
FROM loans AS l
INNER JOIN customers AS c
    ON l.customer_id = c.customer_id
WHERE c.annual_income > 0
  AND l.loan_amount > 0
  AND c.credit_score BETWEEN 300 AND 850
ORDER BY l.loan_id;
