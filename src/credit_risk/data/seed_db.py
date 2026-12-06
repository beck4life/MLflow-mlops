"""Generate a realistic synthetic banking credit database in SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from credit_risk.config import DB_PATH, RANDOM_STATE

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    age INTEGER NOT NULL,
    annual_income REAL NOT NULL,
    credit_score INTEGER NOT NULL,
    employment_years INTEGER NOT NULL,
    existing_debt REAL NOT NULL,
    home_ownership TEXT NOT NULL,
    num_previous_defaults INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS loans (
    loan_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    loan_amount REAL NOT NULL,
    loan_term_months INTEGER NOT NULL,
    interest_rate REAL NOT NULL,
    loan_purpose TEXT NOT NULL,
    defaulted INTEGER NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS prediction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    predicted_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    probability REAL NOT NULL,
    risk_band TEXT NOT NULL,
    approved INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    payload_json TEXT NOT NULL
);
"""


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def seed_database(
    db_path: Path = DB_PATH,
    n_samples: int = 3000,
    seed: int = RANDOM_STATE,
    force: bool = False,
) -> int:
    """Populate SQLite with synthetic customers and loan applications."""
    init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
        if existing > 0 and not force:
            return existing

        if force:
            conn.execute("DELETE FROM loans")
            conn.execute("DELETE FROM customers")

        rng = np.random.default_rng(seed)

        age = rng.integers(21, 70, size=n_samples)
        annual_income = np.round(rng.lognormal(mean=10.7, sigma=0.45, size=n_samples), 2)
        annual_income = np.clip(annual_income, 15_000, 250_000)

        credit_score = np.clip(rng.normal(loc=675, scale=75, size=n_samples), 350, 850).astype(int)
        employment_years = np.clip(
            rng.integers(0, 30, size=n_samples),
            0,
            np.maximum(age - 18, 0),
        )
        dti_base = np.clip(rng.beta(a=2.2, b=5.0, size=n_samples), 0.02, 0.85)
        existing_debt = np.round(annual_income * dti_base, 2)

        home_ownership = rng.choice(
            ["RENT", "MORTGAGE", "OWN"],
            size=n_samples,
            p=[0.45, 0.40, 0.15],
        )
        num_previous_defaults = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.78, 0.15, 0.05, 0.02])

        loan_amount = np.round(
            np.clip(annual_income * rng.uniform(0.08, 0.65, size=n_samples), 2_000, 120_000),
            2,
        )
        loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n_samples, p=[0.1, 0.2, 0.35, 0.2, 0.15])
        interest_rate = np.round(
            np.clip(22.0 - (credit_score - 350) * 0.028 + rng.normal(0, 1.5, size=n_samples), 5.0, 28.0),
            2,
        )
        loan_purpose = rng.choice(
            ["debt_consolidation", "home_improvement", "auto", "business", "personal"],
            size=n_samples,
            p=[0.35, 0.20, 0.18, 0.15, 0.12],
        )

        # Realistic credit-risk log-odds model
        dti = existing_debt / annual_income
        lti = loan_amount / annual_income
        purpose_risk = np.where(loan_purpose == "business", 0.35, np.where(loan_purpose == "debt_consolidation", 0.2, 0.0))
        home_risk = np.where(home_ownership == "RENT", 0.25, -0.15)

        logits = (
            -1.4
            - 0.014 * (credit_score - 650)
            + 2.6 * dti
            + 1.8 * lti
            + 0.07 * (interest_rate - 12.0)
            + 0.85 * num_previous_defaults
            - 0.04 * employment_years
            + purpose_risk
            + home_risk
            + rng.normal(0, 0.55, size=n_samples)
        )
        prob_default = 1.0 / (1.0 + np.exp(-logits))
        defaulted = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)

        customers_rows = [
            (
                i + 1,
                int(age[i]),
                float(annual_income[i]),
                int(credit_score[i]),
                int(employment_years[i]),
                float(existing_debt[i]),
                str(home_ownership[i]),
                int(num_previous_defaults[i]),
            )
            for i in range(n_samples)
        ]
        loans_rows = [
            (
                i + 1,
                i + 1,
                float(loan_amount[i]),
                int(loan_term_months[i]),
                float(interest_rate[i]),
                str(loan_purpose[i]),
                int(defaulted[i]),
            )
            for i in range(n_samples)
        ]

        conn.executemany(
            """
            INSERT INTO customers (
                customer_id, age, annual_income, credit_score,
                employment_years, existing_debt, home_ownership, num_previous_defaults
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            customers_rows,
        )
        conn.executemany(
            """
            INSERT INTO loans (
                loan_id, customer_id, loan_amount, loan_term_months,
                interest_rate, loan_purpose, defaulted
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            loans_rows,
        )
        conn.commit()

    return n_samples


if __name__ == "__main__":
    count = seed_database(force=True)
    print(f"Seeded {count} loan records into {DB_PATH}")
