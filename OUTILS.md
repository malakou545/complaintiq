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
- Principe « human-in-the-loop » : validation humaine obligatoire avant export
