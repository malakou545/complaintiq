# ComplaintIQ

Application d'analyse intelligente des réclamations clients (NLP) : catégorisation,
détection de sentiment/urgence, clustering thématique, score de priorité et
recommandations générées par LLM — le tout dans une interface Streamlit.

> **Aide à la décision** : tous les résultats doivent être relus et validés par
> un humain avant toute action.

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
