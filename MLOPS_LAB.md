# Guía Práctica de MLOps (Hands-On Lab)

Esta guía te lleva paso a paso para **practicar en vivo** cada etapa del ciclo MLOps en este proyecto y entender exactamente qué ocurre "bajo el capó" antes de tu entrevista.

Tiempo estimado: **15–20 minutos**.

---

## Preparación

Ubícate en la carpeta del proyecto:

```bash
cd /home/main-user/Documents/projects/amrop/credit-risk-mlops
```

---

## Práctica 1: Datos y Feature Engineering con SQL

**Qué vas a aprender:** cómo desacoplar la lógica de extracción/transformación en SQL y validar calidad de datos antes de entrenar.

1. Genera (o regenera) la base de datos bancaria en SQLite:
   ```bash
   make seed
   ```
2. Inspecciona las tablas y prueba la consulta de features ([src/credit_risk/data/features.sql](src/credit_risk/data/features.sql)) directamente desde Python:
   ```bash
   uv run python -c "
   from credit_risk.pipeline.ingest import extract_features
   df = extract_features()
   print('Filas:', len(df))
   print(df[['credit_score', 'debt_to_income_ratio', 'loan_to_income_ratio', 'defaulted']].head())
   "
   ```
3. **Observa:** `debt_to_income_ratio` y `loan_to_income_ratio` no existen en las tablas crudas; se calculan en SQL con filtros de integridad (`annual_income > 0`, `credit_score BETWEEN 300 AND 850`) y luego [src/credit_risk/pipeline/ingest.py](src/credit_risk/pipeline/ingest.py) valida esquema y nulos.

---

## Práctica 2: Entrenamiento, Experiment Tracking y Model Registry (MLflow)

**Qué vas a aprender:** cómo comparar modelos candidatos, registrar experimentos y versionar el modelo ganador.

1. Ejecuta el pipeline completo:
   ```bash
   make pipeline
   ```
   Verás en consola los 3 pasos: base lista → extracción SQL → modelo promovido y su `ROC-AUC`.

2. Abre la interfaz de MLflow en una terminal:
   ```bash
   make mlflow
   ```
   Entra a **http://localhost:5000** en tu navegador y revisa:
   - **Experiments → `credit-risk-default`**: compara las dos corridas (`logistic_regression` vs `random_forest`) por `roc_auc`, `f1`, `precision` y `recall`.
   - Entra a una corrida y revisa **Parameters**, **Metrics** y **Artifacts** (ahí está el modelo empaquetado con su `ColumnTransformer`).
   - **Models → `credit-risk-classifier`**: verifica que el ganador quedó registrado como **Version 1**.

3. Revisa también el archivo exportado para producción:
   ```bash
   cat artifacts/model_metadata.json
   ```

---

## Práctica 3: Probar el Quality Gate y crear una Versión 2

**Qué vas a aprender:** cómo evitar que un modelo malo llegue a producción y cómo se ve un reentrenamiento versionado.

1. **Haz fallar el Quality Gate a propósito** exigiendo un `ROC-AUC` imposible (`0.95`):
   ```bash
   MIN_ROC_AUC=0.95 uv run python -m credit_risk.pipeline.run_pipeline
   ```
   Verás un `ValueError: Quality gate failed...`. En producción/CI esto detiene automáticamente el despliegue.

2. **Ahora simula una iteración real de mejora (Versión 2):**
   - Abre [src/credit_risk/pipeline/train.py](src/credit_risk/pipeline/train.py) y en `get_candidate_models()` cambia algún hiperparámetro (por ejemplo, en `RandomForestClassifier` cambia `max_depth=8` a `max_depth=12` o `n_estimators=200`).
   - Vuelve a ejecutar:
     ```bash
     make pipeline
     ```
   - Refresca MLflow (`http://localhost:5000`): ahora verás nuevas corridas en el experimento y **Version 2** en `credit-risk-classifier`.

---

## Práctica 4: Serving con FastAPI, Validación y Reglas de Negocio

**Qué vas a aprender:** cómo exponer el modelo como microservicio, validar contratos de entrada y traducir probabilidades a decisiones bancarias.

1. En otra terminal, levanta la API:
   ```bash
   make serve
   ```
2. Abre Swagger UI en **http://localhost:8000/docs** o prueba por terminal:

   - **Healthcheck y metadata del modelo activo:**
     ```bash
     curl http://localhost:8000/health
     curl http://localhost:8000/model-info
     ```

   - **Caso 1 — Cliente de bajo riesgo (debería devolver `LOW` / `APPROVE`):**
     ```bash
     curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{
         "age": 42,
         "annual_income": 120000,
         "credit_score": 800,
         "employment_years": 12,
         "existing_debt": 5000,
         "loan_amount": 15000,
         "loan_term_months": 36,
         "interest_rate": 7.5,
         "num_previous_defaults": 0,
         "loan_purpose": "home_improvement",
         "home_ownership": "OWN"
       }'
     ```

   - **Caso 2 — Cliente de alto riesgo (debería devolver `HIGH` / `REJECT`):**
     ```bash
     curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{
         "age": 24,
         "annual_income": 22000,
         "credit_score": 480,
         "employment_years": 1,
         "existing_debt": 16000,
         "loan_amount": 15000,
         "loan_term_months": 60,
         "interest_rate": 24.5,
         "num_previous_defaults": 2,
         "loan_purpose": "business",
         "home_ownership": "RENT"
       }'
     ```

   - **Caso 3 — Contrato inválido (debería devolver HTTP `422` por Pydantic):**
     ```bash
     curl -i -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{
         "age": 30,
         "annual_income": 50000,
         "credit_score": 999,
         "employment_years": 3,
         "existing_debt": 4000,
         "loan_amount": 10000,
         "loan_term_months": 24,
         "interest_rate": 11.0,
         "num_previous_defaults": 0,
         "loan_purpose": "personal",
         "home_ownership": "RENT"
       }'
     ```

---

## Práctica 5: Monitoreo y Trazabilidad de Predicciones

**Qué vas a aprender:** cómo auditar decisiones en banca y recolectar datos para detectar *data drift*.

1. Consulta el endpoint de métricas tras haber enviado los requests anteriores:
   ```bash
   curl http://localhost:8000/metrics
   ```
   Verás `total_predictions`, `avg_default_probability`, `avg_latency_ms` y `risk_band_distribution`.

2. Inspecciona directamente la tabla de auditoría `prediction_logs`:
   ```bash
   uv run python -c "
   import sqlite3
   with sqlite3.connect('data/bank_credit.db') as conn:
       for row in conn.execute('SELECT id, predicted_at, model_version, probability, risk_band, latency_ms FROM prediction_logs ORDER BY id DESC LIMIT 5'):
           print(row)
   "
   ```
   **Por qué importa en entrevista:** en banca necesitas saber *qué versión del modelo* tomó *qué decisión* y con *qué datos de entrada* (auditoría regulatoria + base para calcular PSI / *drift* comparando la distribución de entradas en producción vs entrenamiento).

---

## Práctica 6: Tests Automatizados, CI y Contenedor Docker

**Qué vas a aprender:** cómo garantizar calidad en cada cambio de código y empaquetar el servicio para cualquier nube.

1. Ejecuta el linter y la suite de tests (lo mismo que corre [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
   ```bash
   make lint
   make test
   ```
2. Empaqueta y corre el servicio dentro de Docker (detén primero `make serve` si está usando el puerto `8000`):
   ```bash
   make docker-build
   make docker-run
   ```
   Prueba de nuevo `curl http://localhost:8000/health` — el contenedor entrena su modelo base durante el build, tiene `HEALTHCHECK` configurado y responde de inmediato.

---

## Checklist rápido antes de la entrevista

Si después de hacer estas 6 prácticas puedes responder esto en 30 segundos cada una, estás listo:

- [ ] **¿Cómo evitas *training-serving skew*?** → Empaquetando `ColumnTransformer` + modelo en un único `sklearn.Pipeline` y reutilizando exactamente la misma definición de features (`debt_to_income_ratio`, `loan_to_income_ratio`).
- [ ] **¿Cómo controlas que un mal modelo no salga a producción?** → Con tests automatizados en CI + un *Quality Gate* (`MIN_ROC_AUC`) que bloquea el registro/promoción si no supera el umbral.
- [ ] **¿Cómo haces trazabilidad y versionamiento?** → MLflow guarda parámetros, métricas, artefactos y versiones en el Model Registry; la API expone `/model-info` y registra `model_version` en cada predicción.
- [ ] **¿Cómo monitoreas el modelo en producción?** → Latencia, volumen y distribución de probabilidades/bandas en `prediction_logs` (`/metrics`), base para alertas de *data drift* y reentrenamiento.
- [ ] **¿Cómo escalarías esto a AWS?** → SQLite → RDS/Redshift; `run_pipeline.py` → Step Functions/Airflow; MLflow local → MLflow en ECS + S3 (o SageMaker); FastAPI Docker → ECS Fargate / EKS detrás de un ALB.
