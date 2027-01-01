# ComplaintIQ

Application d'analyse intelligente des réclamations clients (NLP) : catégorisation,
détection de sentiment/urgence, clustering thématique, score de priorité et
recommandations générées par LLM — le tout dans une interface Streamlit.

## Stack

Python 3.10+ · pandas · scikit-learn · transformers (DistilBERT) ·
sentence-transformers · BERTopic (UMAP + HDBSCAN) · presidio · pydantic ·
anthropic · streamlit · plotly · python-docx · openpyxl · python-dotenv

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # renseigner ANTHROPIC_API_KEY
```

## Données

Source : [CFPB Consumer Complaints](https://www.consumerfinance.gov/data-research/consumer-complaints/).
Échantillon de 5 000–10 000 lignes, 5–6 produits, via l'onglet Import de l'app
ou `sample_cfpb()` dans `src/loader.py`. Le champ `Issue` n'est **jamais** utilisé
comme entrée du modèle (fuite de données) — uniquement comme étiquette ou référence.

Annotation manuelle de l'urgence :

```bash
python scripts/make_annotations.py data/raw/your_file.csv --n 150
# remplissez la colonne 'urgency' (high/medium/low) dans data/annotations/urgency_annotations.csv
```

## Lancement

```bash
streamlit run app.py
```

## Pipeline

| Module | Rôle |
|---|---|
| `src/loader.py` | Import CSV/Excel/JSON + validation des colonnes |
| `src/preprocess.py` | Nettoyage + masquage PII (Presidio + regex) |
| `src/classify.py` | Catégorie : TF-IDF/logreg → DistilBERT fine-tuné |
| `src/urgency.py` | Urgence : ML + règles (lawyer, fraud, durées, montants) |
| `src/cluster.py` | Thèmes : embeddings + BERTopic (repli KMeans) |
| `src/priority.py` | Score = fréquence × urgence × tendance (3 mois) |
| `src/recommend.py` | Recommandations Claude, JSON validé Pydantic, ids vérifiés |
| `src/evaluate.py` | Métriques classification + urgence (rappel 'high') |
| `src/export.py` | Export Excel (openpyxl) + rapport Word (python-docx) |

## Docker

```bash
docker build -t complaintiq .
docker run -p 8501:8501 --env-file .env complaintiq
```

## Tests

```bash
pytest tests/ -v
```

## Stack MLOps

| Brique | Outil | Fichiers |
|---|---|---|
| Dépendances | Poetry (`pyproject.toml`) + `requirements.txt` | `pyproject.toml` |
| Données | Pandera (schémas `src/schemas.py`) + DVC | `.dvc/`, `src/schemas.py` |
| Expériences | MLflow Tracking + Model Registry | `src/evaluate.py`, `scripts/register_model.py`, `scripts/promote_model.py` |
| Serving | FastAPI + clé API + SQLite | `api/main.py` |
| Orchestration | Prefect flows | `flows/pipeline.py` |
| Monitoring | Evidently (dérive) + Prometheus + Grafana | `scripts/monitor_drift.py`, `monitoring/` |
| Conteneurs | Docker + Compose | `Dockerfile*`, `docker-compose.yml` |
| K8s / IaC | kind + manifests + Terraform | `k8s/`, `terraform/`, `kind-config.yaml` |
| Features | Feast feature store | `feast_repo/` |
| CI/CD | GitHub Actions | `.github/workflows/` |

### Workflow type

```bash
# 1. Entraîner + enregistrer le modèle (MLflow Registry → Staging)
python scripts/register_model.py data/raw/sample.csv

# 2. Promouvoir en Production (ou rollback)
python scripts/promote_model.py --to Production --version 1
python scripts/promote_model.py --rollback
python scripts/promote_model.py --list

# 3. Servir les prédictions (auth JWT ou clé API)
uvicorn api.main:app --port 8000
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"<mdp>"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -H "Authorization: Bearer $TOKEN" -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"complaints":[{"id":"CMP-1","text":"charged twice for subscription"}]}'

# 4. Monitoring dérive + ground truth
python scripts/monitor_drift.py --simulate --reference data/processed/ref.csv
python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv

# 5. Pipeline orchestré (Prefect)
prefect server start &
python flows/pipeline.py --input data/raw/sample.csv

# 6. Stack complète (API + MLflow + Prometheus + Grafana)
docker compose up --build
```

### Démo complète

```bash
bash scripts/demo.sh        # stack → train → registry → promotion → predict → drift
```

### K8s local (kind + Terraform)

```bash
cd terraform && terraform init && terraform apply
# kind create cluster + kubectl apply des manifests + kube-prometheus-stack
```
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

## Technologies transverses

- **Python 3.10+** (Docker : 3.11)
- Seed fixe (`SEED = 42`) sur tout le pipeline
- État applicatif via `st.session_state` (Streamlit)
- Données : CFPB Consumer Complaints (API publique consumerfinance.gov)
- Approche hybride ML + règles métier pour la détection d'urgence
- Principe « human-in-the-loop » : validation humaine obligatoire avant exportnne cahier