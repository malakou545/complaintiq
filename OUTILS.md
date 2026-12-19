# ComplaintIQ — Outils et technologies

## Bibliothèques Python

### NLP / Machine Learning

| Outil | Rôle | Modules |
|---|---|---|
| `scikit-learn` | TF-IDF vectorizer, régression logistique, KMeans, métriques | classify, urgency, cluster (fallback), evaluate |
| `transformers` + `torch` | DistilBERT fine-tuné (catégorisation avancée) | classify.py |
| `sentence-transformers` | Embeddings multilingues (paraphrase-multilingual-MiniLM-L12-v2) | cluster.py |
| `bertopic` | Clustering thématique end-to-end | cluster.py |
| `umap-learn` | Réduction de dimension (5D) avant HDBSCAN | cluster.py |
| `hdbscan` | Clustering par densité | cluster.py |
| `presidio-analyzer` / `presidio-anonymizer` | Détection et masquage des données personnelles (PII) | preprocess.py |

### LLM / API

| Outil | Rôle |
|---|---|
| `anthropic` | Appels API Claude pour les recommandations |
| `python-dotenv` | Chargement de `ANTHROPIC_API_KEY` depuis `.env` |

### Validation / données

| Outil | Rôle |
|---|---|
| `pydantic` | Validation du JSON retourné par le LLM |
| `pandas` | Manipulation des DataFrames (tout le pipeline) |
| `numpy` | Calculs numériques |
| `pyarrow` | Lecture/écriture Parquet |

### Interface / visualisation

| Outil | Rôle |
|---|---|
| `streamlit` | Interface web (5 onglets, data_editor, session_state) |
| `plotly` | Graphiques (barres de tendance, camembert des thèmes) |

### Export

| Outil | Rôle |
|---|---|
| `openpyxl` | Export Excel multi-feuilles |
| `python-docx` | Rapport Word de synthèse |

### Dev / tests / déploiement

| Outil | Rôle |
|---|---|
| `pytest` | Tests unitaires (`tests/test_core.py`) |
| Docker (`python:3.11-slim`) | Conteneurisation + healthcheck |
| `requests` | Téléchargement de l'échantillon CFPB |

## Stack MLOps (ajouts)

### Orchestration / tracking / registry

| Outil | Rôle |
|---|---|
| Poetry (`pyproject.toml`) | Gestion des dépendances + environnements |
| Git / GitHub | Versioning du code + CI/CD |
| MLflow Tracking | Log des expériences et métriques (`src/evaluate.py`) |
| MLflow Model Registry | Versions de modèles, stages Staging/Production/Archived, promotion + rollback (`scripts/register_model.py`, `scripts/promote_model.py`) |
| DVC | Versioning des datasets et artefacts (remote local) |
| Prefect | Orchestration des flows du pipeline (`flows/pipeline.py`) |

### Serving / API

| Outil | Rôle |
|---|---|
| FastAPI | API REST de prédictions (`api/main.py`) |
| Uvicorn | Serveur ASGI |
| SQLite | Persistance des prédictions + version du modèle utilisée |
| Clé API (`X-API-Key`) | Authentification des appels de prédiction |
| `prometheus-fastapi-instrumentator` | Métriques HTTP exposées sur `/metrics` |

### Validation / qualité des données

| Outil | Rôle |
|---|---|
| Pandera | Schémas de validation (raw, processed, predictions) — `src/schemas.py` |
| Evidently | Détection de dérive des données (`scripts/monitor_drift.py`) |
| DummyClassifier | Baseline de référence pour évaluer le vrai modèle |

### Monitoring / observabilité

| Outil | Rôle |
|---|---|
| Prometheus | Scraping des métriques de l'API |
| Grafana | Dashboards de supervision ( provisioning auto ) |

### Infrastructure / déploiement

| Outil | Rôle |
|---|---|
| Docker + Compose | Conteneurs API, MLflow, Prometheus, Grafana |
| Kubernetes (manifests) | Déploiement API + MLflow (`k8s/`) |
| kind | Cluster K8s local pour le labo |
| Terraform | Provisioning du cluster kind + manifests (`terraform/`) |
| GitHub Actions | CI (lint + tests + build) et CD (push image + deploy) |
| Feast | Feature store (features partagées train/serve) |

## Technologies transverses

- **Python 3.10+** (Docker : 3.11)
- Seed fixe (`SEED = 42`) sur tout le pipeline
- État applicatif via `st.session_state` (Streamlit)
- Données : CFPB Consumer Complaints (API publique consumerfinance.gov)
- Approche hybride ML + règles métier pour la détection d'urgence
- Principe « human-in-the-loop » : validation humaine obligatoire avant export
