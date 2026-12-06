# Equivalentes de Vertex AI en MLOps (PoC, Open-Source y Cloud)

**Vertex AI** (Google Cloud) es una plataforma gestionada *todo-en-uno* que agrupa tracking, registro de modelos, pipelines, serving y monitoreo. Al trabajar de forma local/open-source o en otra nube, sus capacidades se mapean así:

## 1. En este PoC vs. Stack Open-Source en producción

La herramienta central que reemplaza el núcleo de MLOps de Vertex AI aquí es **MLflow**, complementada por herramientas ligeras para cada etapa:

| Módulo en Vertex AI (GCP) | Qué usamos en este PoC | Equivalente Open-Source en producción |
|---|---|---|
| **Experiments & Model Registry** | **MLflow** | **MLflow** (o Weights & Biases) |
| **Endpoints (Model Serving)** | **FastAPI + Docker** | FastAPI / BentoML / KServe |
| **Vertex AI Pipelines** | `run_pipeline.py` + `Makefile` | **Prefect**, **Airflow** o **Kubeflow Pipelines** |
| **Model Monitoring** | `prediction_logs` + `/metrics` | **Evidently AI** + Prometheus/Grafana |
| **Feature Store** | `features.sql` (SQLite) | **Feast** (o dbt + Data Warehouse) |

## 2. Equivalente directo en otras nubes

- **AWS:** **Amazon SageMaker** (reemplazo 1 a 1 de Vertex AI; además soporta **MLflow gestionado** nativamente).
- **Azure:** **Azure Machine Learning (Azure ML)** (también integra MLflow para tracking y registro).
- **Agnóstico a la nube (Open-Source / On-Premise):** **MLflow** + orquestador (**Airflow** / **Prefect**) + contenedores (**Docker** / **Kubernetes**).
