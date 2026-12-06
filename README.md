# Credit Risk MLOps PoC

PoC simple, limpio y listo para producción local de un flujo **MLOps end-to-end** aplicado a **riesgo de impago bancario (Credit Risk)**.

Diseñado para cubrir de forma práctica el ciclo completo de ML en producción:
**SQL Feature Engineering → Experiment Tracking & Model Registry (MLflow) → Quality Gate → Serving (FastAPI) → Monitoreo básico → Docker & CI/CD**.

---

## Arquitectura

```text
+-------------------+      features.sql      +--------------------------+
| SQLite (Banking)  | ---------------------> | Pipeline de Entrenamiento|
| - customers       |   DTI, LTI, joins      | - LogisticRegression     |
| - loans           |                        | - RandomForest           |
+-------------------+                        | - Quality Gate (AUC>=.75)|
                                             +------------+-------------+
                                                          |
                                     Track & Register     |     Export artifact
                                    +---------------------+---------------------+
                                    v                                           v
                        +-----------------------+                   +-----------------------+
                        |   MLflow Tracking &   |                   |   FastAPI Service     |
                        |    Model Registry     |                   | - GET  /health        |
                        |  (mlflow.db + UI)     |                   | - GET  /model-info    |
                        +-----------------------+                   | - POST /predict       |
                                                                    | - GET  /metrics       |
                                                                    +-----------+-----------+
                                                                                |
                                                                                v
                                                                    prediction_logs (SQLite)
```

---

## Quickstart (2 minutos)

```bash
# 1. Instalar dependencias
make install

# 2. Ejecutar pipeline completo (seed SQLite -> SQL features -> train -> MLflow -> export modelo)
make pipeline

# 3. Levantar API FastAPI (Swagger en http://localhost:8000/docs)
make serve

# 4. (En otra terminal) Ver experimentos y registro de modelos en MLflow UI (http://localhost:5000)
make mlflow

# 5. Ejecutar tests y linter
make test
make lint
```

### Probar predicción con `curl`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "annual_income": 65000,
    "credit_score": 710,
    "employment_years": 6,
    "existing_debt": 12000,
    "loan_amount": 18000,
    "loan_term_months": 36,
    "interest_rate": 10.5,
    "num_previous_defaults": 0,
    "loan_purpose": "debt_consolidation",
    "home_ownership": "MORTGAGE"
  }'
```

### Ejecutar con Docker

```bash
make docker-build
make docker-run
```

---

## Guía rápida para defender este PoC en la entrevista

1. **Impacto de negocio (Banca)**:
   - El modelo no solo devuelve una probabilidad (`0.18`), sino una **decisión accionable** (`LOW/MEDIUM/HIGH` → `APPROVE`, `MANUAL_REVIEW`, `REJECT`).
   - Se optimiza **ROC-AUC** y se monitorea **Precision/Recall** porque en banca un falso negativo (aprobar un impago) cuesta capital, mientras que un falso positivo (rechazar un buen cliente) cuesta ingresos.

2. **SQL y Calidad de Datos (`features.sql` + `ingest.py`)**:
   - Las features financieras clave (`debt_to_income_ratio`, `loan_to_income_ratio`) se calculan con SQL sobre tablas normalizadas (`customers` y `loans`) con filtros de calidad y validaciones explícitas antes de entrenar.

3. **Prevención de Training-Serving Skew (`train.py`)**:
   - Todo el preprocesamiento (`StandardScaler` + `OneHotEncoder`) vive dentro de un `sklearn.pipeline.Pipeline` serializado como un único artefacto. En producción la API consume exactamente la misma transformación que se usó al entrenar.

4. **Gobernanza y Quality Gate (`MLflow` + `MIN_ROC_AUC`)**:
   - Cada corrida registra parámetros, métricas y artefactos en MLflow.
   - El pipeline compara candidatos (`LogisticRegression` vs `RandomForest`) y **bloquea la promoción** si el mejor modelo no supera el umbral mínimo de `ROC-AUC`.

5. **Observabilidad y Evolución en Producción (`/metrics` + `prediction_logs`)**:
   - Cada predicción registra probabilidad, banda de riesgo, versión del modelo y latencia en milisegundos.
   - En un paso siguiente hacia nube (AWS), esto escala naturalmente a **AWS ECS/Fargate** (Docker + FastAPI), **RDS/Redshift** (SQL), **S3 + MLflow/SageMaker Model Registry**, **Airflow/Step Functions** para reentrenamiento programado y alertas de **Data Drift** (PSI/Evidently) sobre `prediction_logs`.
