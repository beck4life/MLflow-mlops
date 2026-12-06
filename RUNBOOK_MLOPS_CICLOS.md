# Runbook Operativo: Ejecutar 2 Ciclos Completos de MLOps Hoy

Sigue estos pasos en orden (copiar y pegar) para correr **2 ciclos completos de MLOps** de principio a fin:
**Datos (SQL) → Entrenamiento + Quality Gate → Registro en MLflow → Despliegue (FastAPI / Docker) → Predicciones y Monitoreo → Reentrenamiento (v2) y Redespliegue.**

---

## Paso 0: Ubicarse en el proyecto y verificar entorno

Abre **3 terminales** (Terminal A para comandos/pipeline, Terminal B para MLflow UI, Terminal C para la API) y en todas entra a la carpeta del proyecto:

```bash
cd /home/main-user/Documents/projects/amrop/credit-risk-mlops
```

En la **Terminal A**, instala/sincroniza dependencias:

```bash
make install
```

---

# CICLO 1: Entrenamiento y Despliegue del Modelo v1 (Baseline)

## 1.1 Ejecutar el pipeline de datos y entrenamiento (Terminal A)

Esto genera la base SQLite (`data/bank_credit.db`), extrae features con `features.sql`, entrena `LogisticRegression` y `RandomForest`, valida el *Quality Gate* (`ROC-AUC >= 0.75`), registra el ganador en MLflow como **v1** y exporta `artifacts/model.joblib`.

```bash
make pipeline
```

Salida esperada al final:
```text
[1/3] Database ready (3000 loans in .../data/bank_credit.db)
[2/3] Extracted 3000 validated rows via SQL (...)
[3/3] Promoted 'logistic_regression' (ROC-AUC=0.811, F1=0.6963) -> .../artifacts/model.joblib
```

## 1.2 Levantar MLflow UI para ver el Ciclo 1 (Terminal B)

```bash
make mlflow
```

Abre en tu navegador: **http://localhost:5000**
- En **Experiments → `credit-risk-default`** verás las 2 corridas (`logistic_regression` y `random_forest`) con sus métricas.
- En **Models → `credit-risk-classifier`** verás registrada la **Version 1**.

## 1.3 Desplegar el modelo como servicio API (Terminal C)

```bash
make serve
```

Abre Swagger en tu navegador: **http://localhost:8000/docs**

## 1.4 Verificar el servicio y enviar predicciones (Terminal A)

Verifica salud y qué versión está desplegada:

```bash
curl -s http://localhost:8000/health && echo
curl -s http://localhost:8000/model-info && echo
```
Confirma que `"model_version"` sea `"1"` (o la versión actual registrada).

Envía **2 predicciones** (un cliente de bajo riesgo y uno de alto riesgo):

```bash
# Cliente bajo riesgo -> debería recomendar APPROVE
curl -s -X POST http://localhost:8000/predict \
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
  }' && echo

# Cliente alto riesgo -> debería recomendar REJECT
curl -s -X POST http://localhost:8000/predict \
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
  }' && echo
```

## 1.5 Revisar el monitoreo del Ciclo 1 (Terminal A)

```bash
curl -s http://localhost:8000/metrics && echo
```
Verás el conteo de predicciones, probabilidad promedio, latencia promedio en ms y distribución por banda (`LOW`, `MEDIUM`, `HIGH`).

**Ciclo 1 completado.**

---

# CICLO 2: Quality Gate, Reentrenamiento (v2) y Redespliegue

Ahora simulamos una segunda iteración real: primero probamos que el sistema **rechaza un modelo que no cumple el umbral**, y luego reentrenamos con nuevos parámetros/datos para promover la **v2** y redesplegarla.

## 2.1 Verificar que el Quality Gate bloquea un modelo insuficiente (Terminal A)

```bash
MIN_ROC_AUC=0.95 uv run python -m credit_risk.pipeline.run_pipeline
```
Debe fallar con `ValueError: Quality gate failed...` y **no** reemplazar el modelo en producción.

## 2.2 Reentrenar con nuevos datos/semilla para generar la v2 (Terminal A)

Regenera datos frescos y corre un nuevo ciclo de entrenamiento con una semilla distinta (o edita hiperparámetros en `src/credit_risk/pipeline/train.py`, por ejemplo `n_estimators=200` y `max_depth=10` en `RandomForestClassifier`):

```bash
RANDOM_STATE=99 uv run python -m credit_risk.data.seed_db
RANDOM_STATE=99 uv run python -m credit_risk.pipeline.run_pipeline
```

## 2.3 Comparar Ciclo 1 vs Ciclo 2 en MLflow UI

Refresca **http://localhost:5000**:
- En **Experiments → `credit-risk-default`** ahora tienes las corridas del Ciclo 1 y del Ciclo 2 (puedes seleccionarlas y dar clic en **Compare**).
- En **Models → `credit-risk-classifier`** verás la nueva versión (**Version 2**).

## 2.4 Redesplegar la API con la nueva versión (Terminal C)

En la **Terminal C**, detén la API con `Ctrl + C` y vuelve a levantarla para que cargue el nuevo `artifacts/model.joblib`:

```bash
make serve
```

## 2.5 Verificar que producción ya sirve la nueva versión (Terminal A)

```bash
curl -s http://localhost:8000/model-info && echo
```
Confirma que `"model_version"` ahora es `"2"` (y que `mlflow_run_id` y `trained_at` cambiaron).

Envía otra predicción y verifica el monitoreo actualizado:

```bash
curl -s -X POST http://localhost:8000/predict \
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
  }' && echo

curl -s http://localhost:8000/metrics && echo
```

---

## Paso Extra (Opcional): Despliegue contenerizado con Docker + Validación CI

1. Valida linting y tests automatizados (Terminal A):
   ```bash
   make lint
   make test
   ```
2. Detén `make serve` en la Terminal C (`Ctrl + C`) para liberar el puerto `8000`, y despliega en Docker (Terminal A):
   ```bash
   make docker-build
   make docker-run
   ```
3. Prueba el contenedor desde otra terminal:
   ```bash
   curl -s http://localhost:8000/health && echo
   curl -s http://localhost:8000/model-info && echo
   ```

**Listo:** con esto habrás ejecutado y verificado hoy mismo **2 ciclos completos de MLOps** (entrenamiento, tracking, quality gate, versionamiento, despliegue local y en Docker, inferencia y monitoreo).
