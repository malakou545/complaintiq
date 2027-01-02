# ComplaintIQ — Guide complet du projet

> Application d'analyse intelligente de réclamations clients : NLP, clustering,
scores de priorité, recommandations LLM, et stack MLOps complète
>(MLflow, FastAPI, Docker, Prefect, Kubernetes, monitoring…).

Ce document explique **chaque partie du projet**, **chaque outil**, et
**comment l'utiliser** — de la prise en main à la soutenance.

---

## Table des matières

1. [Vue d'ensemble](#1-vue-densemble)
2. [Architecture](#2-architecture)
3. [Le pipeline NLP — module par module](#3-le-pipeline-nlp--module-par-module)
4. [L'interface Streamlit (`app.py`)](#4-linterface-streamlit-apppy)
5. [L'API FastAPI + interface web (`api/`)](#5-lapi-fastapi--interface-web-api)
6. [La stack MLOps — outil par outil](#6-la-stack-mlops--outil-par-outil)
7. [Commandes utiles (aide-mémoire)](#7-commandes-utiles-aide-mémoire)
8. [Les données](#8-les-données)
9. [Limites connues et points de soutenance](#9-limites-connu-es-et-points-de-soutenance)
10. [FAQ jury](#10-faq-jury)

---

## 1. Vue d'ensemble

ComplaintIQ ingère des réclamations clients (CSV / Excel / JSON, ou échantillon
de la base publique CFPB américaine) et en extrait automatiquement :

- une **catégorie** (Fraud, Billing, Mortgage…) via TF-IDF + régression
  logistique, avec option DistilBERT ;
- un **niveau d'urgence** (low / medium / high) via un hybride
  ML + moteur de règles explicable ;
- des **thèmes récurrents** par clustering (BERTopic, ou repli KMeans+TF-IDF) ;
- un **score de priorité** par thème = fréquence × urgence × tendance ;
- des **recommandations** générées par un LLM (Claude ou Groq) strictement
  fondées sur les réclamations fournies.

**Principe directeur : human-in-the-loop.** Aucun résultat n'est exporté sans
validation humaine. Le champ `Issue` n'est **jamais** une feature du modèle
(fuite de données) — il sert uniquement d'étiquette d'entraînement.

Deux faces applicatives :

| Interface | Fichier | Rôle |
|---|---|---|
| Streamlit | `app.py` | Démo interactive complète (5 onglets) — validation humaine |
| FastAPI + web | `api/main.py`, `api/static/index.html` | Serving MLOps : prédictions, analyse batch, historique SQLite |

---

## 2. Architecture

```
                        ┌─────────────────────────────────────────┐
   CSV/XLSX/JSON ──────►│  loader.py   (chargement + alias colonnes)│
   ou échantillon CFPB  └──────────────┬──────────────────────────┘
                                       ▼
                        ┌─────────────────────────────────────────┐
                        │  preprocess.py (nettoyage + PII Presidio)│
                        └──────────────┬──────────────────────────┘
                                       ▼
        ┌──────────────┬──────────────┼──────────────┬──────────────┐
        ▼              ▼              ▼              ▼              ▼
  classify.py     urgency.py     cluster.py    priority.py    recommend.py
  (catégorie)     (urgence)      (thèmes)      (score)        (reco LLM)
        │              │              │              │              │
        └──────────────┴──────┬───────┴──────────────┴──────────────┘
                              ▼
              evaluate.py (métriques + MLflow)   export.py (Excel/Word)
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
   app.py (Streamlit)    api/main.py (FastAPI)   flows/pipeline.py (Prefect)
   UI de démo            API + dashboard web    Orchestration batch
```

**Stack MLOps autour** : MLflow (tracking + registry), DVC (données),
Docker Compose (services), GitHub Actions (CI/CD), Prometheus + Grafana
(monitoring), Evidently (dérive), Kubernetes + Terraform + kind (infra),
Feast (feature store), Pandera (validation de schémas), pytest (tests).

---

## 3. Le pipeline NLP — module par module

### `src/loader.py` — chargement des données

- **Rôle** : lit CSV / XLSX / JSON, normalise les colonnes par **alias**
  (ex. `Consumer complaint narrative`, `Issue`, `Date received` — couvre les
  exports CFPB et les noms FR/EN), génère des ids `CMP-XXXXX`.
- **`sample_cfpb(n, seed, products)`** : télécharge un échantillon réel depuis
  l'API publique consumerfinance.gov.
- **Colonnes requises** : `text`, `product`, `date` ; optionnelles : `issue`,
  `company`. Erreur claire (`InvalidFileError`) si absent.
- **Utilisation** : `df = load_complaints("data/raw/mon_fichier.csv")`

### `src/preprocess.py` — nettoyage + anonymisation PII

- **Rôle** : normalisation Unicode (NFKC), masquage des données personnelles
  via **Microsoft Presidio** (emails, téléphones, cartes bancaires, IBAN…) +
  regex de secours. Sortie : `clean_text` (seule entrée autorisée des modèles)
  + `pii_types` (types détectés, pour audit RGPD).
- **Mode dégradé** : si Presidio absent → regex simples uniquement.
- **Par batch de 500** pour maîtriser la mémoire.
- **Utilisation** : `df = preprocess(df, anonymize=True)`

### `src/classify.py` — catégorisation

- **Baseline** : `TfidfVectorizer` (1-2 grammes, `sublinear_tf`,
  `strip_accents`) + `LogisticRegression` (C=4, `class_weight="balanced"`).
- **Avancé (optionnel)** : `TransformerClassifier` — DistilBERT fine-tuné,
  chargement lazy, repli automatique si pas de GPU/dépendances.
- **`prepare_labels`** : regroupement des classes rares dans `"Other"`
  (top 12 conservées) — évite les classes à 1 exemple.
- **Seuil 0.6** : confiance < seuil → flag `needs_review` (« à relire »).
- **`issue` jamais en entrée** : utilisé uniquement comme source d'étiquettes.
- **Utilisation** :
  ```python
  labeled = prepare_labels(df, label_col="issue")
  clf = BaselineClassifier().fit(labeled["clean_text"], labeled["label"])
  preds = clf.predict(df["clean_text"], threshold=0.6)
  ```

### `src/urgency.py` — détection d'urgence

- **Hybride** : `UrgencyModel` (TF-IDF + logreg) entraîné sur annotation
  manuelle (`scripts/make_annotations.py`) **+ moteur de règles**
  (`rule_based_score`) qui peut **relever** le niveau mais jamais l'abaisser.
- **Règles** : mots-clés pondérés (lawyer, fraud, deceased, harassment…),
  durées (« for X months »), montants ($) — chaque règle retourne son score
  et ses **raisons** (explicabilité).
- **Niveaux** : `score_to_level(score)` → low / medium / high.
- **Utilisation** : `score, reasons = rule_based_score("my escrow is missing $12000")`

### `src/cluster.py` — clustering thématique

- **Principal** : embeddings `paraphrase-multilingual-MiniLM-L12-v2`
  (sentence-transformers) → BERTopic (UMAP 5 dims + HDBSCAN).
- **Repli automatique** : KMeans + TF-IDF si BERTopic/UMAP indisponible
  (c'est le mode de l'image API allégée — `pipeline: kmeans-tfidf`).
- Thème `-1` = « Non classé » ; exemples = plus représentatifs.
- **Utilisation** : `topics = TopicClusterer(min_topic_size=10).fit_transform(texts, df=df)`

### `src/priority.py` — score de priorité

- **Formule** : `score = fréquence_normalisée × urgence_normalisée × tendance`
  avec tendance bornée [0.5, 2] (ratio volume 3 derniers mois vs 3 précédents,
  lissage +1).
- **Utilisation** : `prio = compute_theme_priorities(df, topic_col="topic_id")`

### `src/recommend.py` — recommandations LLM

- **Un appel LLM par thème prioritaire** ; prompt strict « n'utiliser QUE les
  réclamations fournies » ; sortie JSON validée par Pydantic ; `source_ids`
  vérifiés contre les vraies ids ; retry ×2 ; max 12 réclamations × 1200 cars.
- **Providers** (auto-sélection) :
  - `ANTHROPIC_API_KEY` → Claude (`claude-sonnet-4-5` par défaut)
  - `GROQ_API_KEY` → Groq (`openai/gpt-oss-120b` par défaut), via API
    compatible OpenAI — aucune dépendance supplémentaire.
- **Utilisation** : `reports = generate_recommendations(themes, df=df, top_n=5)`

### `src/evaluate.py` — évaluation

- `split_train_val_test()` : split stratifié **70/10/20**.
- `evaluate_dummy_baseline()` : DummyClassifier stratifié = **modèle de
  référence** pour prouver l'intérêt du modèle entraîné.
- `log_eval_to_mlflow()` : log params/métriques/artefacts dans MLflow.
- Éval urgence : rappel sur la classe `high` (la plus critique).

### `src/schemas.py` — validation Pandera

- Schémas `RawComplaints`, `ProcessedComplaints`, etc. + helper `check_schema()`.
- Appliqués dans `flows/pipeline.py` après chargement et prétraitement.

### `src/export.py` — exports

- Excel multi-feuilles (openpyxl) + rapport Word de synthèse (python-docx).
- **Bloqué** tant que les corrections ne sont pas « validées » dans l'UI
  (garde-fou human-in-the-loop).

---

## 4. L'interface Streamlit (`app.py`)

5 onglets :

| Onglet | Contenu |
|---|---|
| **1. Import** | Upload fichier ou échantillon CFPB ; visualisation du nettoyage/PII |
| **2. Résultats** | `data_editor` pour corriger catégories/urgences manuellement ; flag « à relire » |
| **3. Thèmes** | clustering + scores de priorité, graphiques plotly |
| **4. Recommandations** | appels LLM (Claude ou Groq) par thème prioritaire |
| **5. Export** | Excel + Word, débloqué après validation humaine |

**Lancement** : `streamlit run app.py` → http://localhost:8501

**Clé LLM** : `.env` avec `GROQ_API_KEY` (fonctionne, vérifié) ou
`ANTHROPIC_API_KEY`. Redémarrer Streamlit après modification de `.env`.

---

## 5. L'API FastAPI + interface web (`api/`)

### Endpoints (`api/main.py`)

| Endpoint | Méthode | Auth | Rôle |
|---|---|---|---|
| `/` | GET | non | **Dashboard web** (HTML/CSS/JS vanilla, `api/static/index.html`) |
| `/health` | GET | non | statut + modèle chargé |
| `/model` | GET | non | version + source du modèle |
| `/auth/register` | POST | non | crée un compte → renvoie un JWT |
| `/auth/login` | POST | non | identifiants → JWT Bearer |
| `/auth/me` | GET | JWT | utilisateur courant (role + status) |
| `/auth/password` | POST | JWT | changement de mot de passe |
| `/admin/users` | GET | admin | liste des comptes |
| `/admin/users/{id}/status` | POST | admin | activer / suspendre |
| `/admin/users/{id}/role` | POST | admin | changer le rôle |
| `/admin/audit` | GET | admin | journal d'audit |
| `/complaints` | POST | JWT | dépôt réclamation (objet + texte + PJ ≤5 Mo) → catégorie/urgence auto, n° suivi `CIQ-XXXXXXXX` |
| `/complaints/mine` | GET | JWT | mes réclamations (client) |
| `/complaints` | GET | agent/manager/admin | file de tickets triée par urgence |
| `/complaints/{id}` | GET | propriétaire ou staff | détail + historique + messages |
| `/complaints/{id}/messages` | POST | JWT | réponse (client/agent, brouillon staff) |
| `/complaints/{id}/status` | POST | staff | cycle de vie new→in_progress→resolved→closed |
| `/complaints/{id}/category` | POST | staff | correction → `category_corrections` |
| `/complaints/{id}/escalate` | POST | staff | escalade avec motif |
| `/complaints/{id}/rating` | POST | client propriétaire | notation 1-5 (après résolution) |
| `/complaints/{id}/attachment` | GET | propriétaire ou staff | téléchargement PJ |
| `/predict` | POST | JWT ou `X-API-Key` | batch de textes → catégorie + urgence ; **persiste en SQLite** |
| `/analyze` | POST | JWT ou `X-API-Key` | **upload fichier** → pipeline complet (nettoyage→PII→catégorie→urgence→thèmes→priorités) |
| `/predictions` | GET | JWT ou `X-API-Key` | historique SQLite |
| `/metrics` | GET | non | métriques Prometheus |
| `/docs` | GET | non | Swagger UI |

### Interface web (`api/static/index.html`)

- **Onglet « Analyse fichier »** : upload CSV/XLSX/JSON → stats, thèmes
  prioritaires (barres de score, mots-clés, exemples), tableau filtrable de
  toutes les lignes (recherche, filtres catégorie/urgence/« à relire »),
  export CSV côté client. Bouton « Utiliser l'exemple CSV » sans fichier.
- **Onglet « Prédictions rapides »** : saisie multi-lignes → résultats.
- **Onglet « Historique »** : toutes les prédictions persistées.
- **Authentification JWT** : écran de login/inscription (overlay), token
  Bearer mémorisé dans `localStorage`, déconnexion, retour au login sur 401.

### Sécurité, rôles & persistance

- **JWT** (`api/auth.py`) : `/auth/register` et `/auth/login` émettent un
  token HS256 signé avec `JWT_SECRET` (env), expiration `JWT_EXPIRE_MINUTES`
  (défaut 24 h). Mots de passe hashés bcrypt. Comptes dans SQLite
  `AUTH_DB` (défaut `data/processed/users.db`). Bootstrap optionnel via
  `AUTH_BOOTSTRAP_USER` / `AUTH_BOOTSTRAP_PASSWORD` (crée ou promeut admin).
- **Rôles** : `client`, `agent`, `manager`, `ds`, `admin`. À l'inscription
  le choix est limité à client/agent/manager/ds (`admin` refusé) ; `client`
  est actif immédiatement, les autres rôles restent `pending` jusqu'à
  validation admin. Permissions revérifiées en base à chaque requête
  (`require_role()`) — un changement de rôle/statut est effectif sans
  re-login. `X-API-Key` = accès machine **limité** aux endpoints ML (`/predict`, `/predictions`, `/analyze`) — jamais admin.
- **Admin** : `GET /admin/users`, `POST /admin/users/{id}/status`,
  `POST /admin/users/{id}/role`, `GET /admin/audit` — actions journalisées
  dans `audit_log`.
- **Premier admin** : uniquement via `AUTH_BOOTSTRAP_USER` /
  `AUTH_BOOTSTRAP_PASSWORD` (compose/k8s) ou la CLI
  `python scripts/create_admin.py --username admin` (mot de passe via
  `--password` ou `ADMIN_PASSWORD`). Jamais de mot de passe par défaut.
- **Mot de passe** : chaque utilisateur le change via `POST /auth/password`
  (ancien + nouveau, ≥ 8 caractères) ou la page « Mon profil » du dashboard.
- **Domaine réclamations** (`api/db.py`, base `COMPLAINTS_DB`) :
  `complaints` (statuts new/in_progress/resolved/closed, escalade,
  `text` original + `anonymized_text` — seul l'anonymisé part au LLM et au
  réentraînement), `complaint_events` (historique de cycle de vie),
  `complaint_messages` (réponses, brouillons LLM, notation client 1-5),
  `category_corrections` (corrections réutilisables pour le réentraînement).
- **Fichiers joints** : `ATTACHMENTS_DIR` (défaut `data/attachments`), hors
  dossier public, extensions + 5 Mo max, téléchargement après contrôle
  des droits.
- `X-API-Key` comparée à `PREDICTION_API_KEY` (env) : accès machine limité à `/predict`, `/predictions`, `/analyze` (rôle `api`, tout le reste → 403). Absente ou fausse → 401.
- SQLite `data/processed/predictions.db` : table `predictions` avec
  `id, text, pred_category, category_confidence, urgency, model_version,
  prediction_ts` — chaque prédiction `/predict` y est enregistrée.

### Lancement

```bash
docker compose up -d --build api     # http://localhost:8000
docker compose exec api uvicorn api.main:app --host 0.0.0.0 --port 8000  # ou local
```

---

## 6. La stack MLOps — outil par outil

### Python + environnements

- **Python 3.10+** (Docker : 3.11) ; seed `SEED = 42` partout.
- **`requirements.txt`** : deps complètes (torch, transformers, bertopic…).
- **`requirements-api.txt`** : deps minimales de l'API (pas de torch — image
  allégée, ~2 min de build au lieu de ~30).
- **`pyproject.toml`** : config **Poetry** complète (deps + groups dev +
  pytest/ruff). Le binaire `poetry` n'est pas installé sur la machine —
  `pip install -r requirements.txt` fait la même chose.

### Git + GitHub

- Dépôt local initialisé, **12 commits** sur `main`, `.gitignore` complet
  (données, modèles, `.env`, `predictions.db`, `dvc-remote/`).
- **Reste à faire** : `git remote add origin <url>` + `git push` pour activer
  la CI/CD.

### Tests : pytest + Pandera

```bash
python -m pytest tests/ -q     # 20 tests : core, schemas, evaluate
```

- `tests/test_core.py` : pipeline NLP (loader, preprocess, classify, urgency…)
- `tests/test_schemas.py` : validation Pandera
- `tests/test_evaluate.py` : split + baseline + MLflow logging

### MLflow — Tracking

- `src/evaluate.py::log_eval_to_mlflow()` : log params, métriques (F1 macro,
  précision, rappel, log-loss), artefacts.
- **UI** : http://localhost:5000 (conteneur `mlflow`)

### MLflow — Model Registry + promotion/rollback

```bash
# Données réelles CFPB (dataset HuggingFace, narratives publiques)
python scripts/fetch_cfpb.py --n 5000 --out data/raw/cfpb_complaints.csv

# Enregistrer une version (entraînement + tracking + registry + baseline)
python scripts/register_model.py data/raw/cfpb_complaints.csv --label-col issue

# Lister les versions
python scripts/promote_model.py --list

# Promouvoir la dernière version en Production
python scripts/promote_model.py --to Production

# Rollback à la version Production précédente
python scripts/promote_model.py --rollback
```

En Docker (mlflow local absent sous Python 3.14) :
```bash
docker compose exec mlflow python scripts/register_model.py /app/data/raw/demo_complaints.csv --label-col issue
```

**Vérifié** : v1→v4 enregistrées, promotion Production, rollback v2→v1 OK.

### DVC — versionnement de données

- `.dvc/config` : remote **local** `dvc-remote/` (pour le TP, pas de cloud).
- Usage :
  ```bash
  dvc add data/raw/demo_complaints.csv   # crée le .dvc + copie dans le cache
  dvc push                               # envoie vers le remote local
  dvc pull                               # restaure les données
  ```
- Le `.dvc` est commité dans git, les données brutes restent hors git.
- **Vérifié** : add + push réels effectués.

### Docker + Docker Compose

```bash
docker compose up -d --build     # api:8000, mlflow:5000, prometheus:9090, grafana:3000
docker compose ps               # statut
docker compose logs -f api      # logs
```

Services : `api` (FastAPI+UI), `mlflow` (tracking+registry, SQLite backend),
`prometheus` (scrape), `grafana` (dashboards provisionnés).

### GitHub Actions — CI/CD

- `.github/workflows/ci.yml` : ruff + pytest + build des 3 images à chaque push.
- `.github/workflows/cd.yml` : sur tag `v*` → push images ghcr + `kubectl rollout`.
- **Non exécuté** : nécessite `git remote add origin` + push sur GitHub.

### Evidently — détection de dérive

```bash
python scripts/monitor_drift.py --reference data/processed/reference.csv \
    --current data/processed/current.csv
python scripts/monitor_drift.py --simulate    # génère données dérivées
```

- **Evidently** (rapport HTML + `DataDriftTable`) si installé, sinon
  **fallback scipy** : KS 2-échantillons (colonnes numériques) + chi-deux
  (catégorielles), p < 0.05 → dérive.
- Sorties : `drift_metrics.json` + `drift_report.html`.
- **Vérifié** : `drift_detected: true` sur données simulées (text_len,
n_words, n_digits).

### Ground truth — évaluation sur vrais labels

Quand les vraies réponses arrivent (ex. correction humaine) :

```bash
# data/annotations/labeled.csv : id,true_category[,true_urgency]
python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv
```

Évalue les prédictions persistées en SQLite → `ground_truth_metrics.json`.
**Vérifié** : accuracy 0.67 sur 6 échantillons.

### Prometheus + Grafana

- `monitoring/prometheus.yml` : scrape `api:8000/metrics`.
- `monitoring/grafana/` : provisioning datasource + dashboard « ComplaintIQ API »
  (requêtes HTTP, latence, codes retour).
- **UI** : Grafana http://localhost:3000 (admin/admin), Prometheus :9090.
- **Vérifié** : `up=1`, requêtes visibles pendant la démo.

### Prefect — orchestration

`flows/pipeline.py` : flow à 8 tasks chaînées —
`load → validate(Pandera) → preprocess → train → cluster → priorities → export`.

```bash
python flows/pipeline.py    # ou via l'UI Prefect
```

- **Vérifié** : 8/8 tasks Completed, Excel exporté (400 lignes, 5 thèmes).
- Fallback règles d'urgence intégré quand pas de fichier d'annotations.

### Kubernetes + Terraform + kind

- `k8s/` : namespace, configmap, deployment+service API, deployment MLflow.
- `kind-config.yaml` : cluster local_kind pour le labo.
- `terraform/main.tf` : crée le cluster kind + `kubectl apply` +
  kube-prometheus-stack.
- **Non exécuté** : `kind`/`terraform` non installés — manifestes YAML validés.

### Feast — feature store (parcours complémentaire)

`feast_repo/` : entité `product`, FeatureView `product_complaint_stats`
(`complaint_count_30d`, `urgency_mean_30d`).

```bash
cd feast_repo
python repo.py              # génère le parquet de features si absent
feast apply                 # enregistre le feature store
feast materialize 2020-01-01 2030-01-01   # alimente l'online store SQLite
```

```python
from feast_repo.repo import get_online_features, get_historical_features
get_online_features(["Credit card", "Mortgage"])          # serving temps réel
get_historical_features(entity_df)                        # entraînement point-in-time
```

- **Vérifié** : apply + materialize + les deux lectures retournent des valeurs
  correctes (urgency_mean 4.0/2.0/1.0 pour high/medium/low).
- `ttl=None` : stats agrégées rafraîchies par job batch, pas d'expiration.

### SQLite + clé API + baseline + split + promotion (récap)

| Exigence | Implémentation | Statut |
|---|---|---|
| SQLite prédictions + version | table `predictions`, `model_version`, `prediction_ts` | ✅ vérifié en base |
| Clé API | header `X-API-Key` = `PREDICTION_API_KEY` | ✅ 401/200 testés |
| Auth JWT | `/auth/register` + `/auth/login` → Bearer HS256, bcrypt, expiration | ✅ 11 tests (`tests/test_auth.py`) |
| Baseline simple | `evaluate_dummy_baseline()` DummyClassifier stratifié | ✅ |
| Train/Val/Test | `split_train_val_test()` 70/10/20 stratifié | ✅ |
| Promotion explicite | `promote_model.py --to Production` | ✅ v4 promue |
| Rollback | `promote_model.py --rollback` (inclut versions Archived) | ✅ v1 restaurée |
| Dérive simulée | `monitor_drift.py --simulate` | ✅ drift_detected:true |
| Ground truth | `eval_ground_truth.py` sur labels réels | ✅ accuracy 0.67 |

---

## 7. Commandes utiles (aide-mémoire)

```bash
# ── Tests ──────────────────────────────────────────────
python -m pytest tests/ -q

# ── App Streamlit (démo complète) ──────────────────────
streamlit run app.py            # http://localhost:8501

# ── API + UI web + monitoring ──────────────────────────
docker compose up -d --build    # api:8000 mlflow:5000 prometheus:9090 grafana:3000
curl http://localhost:8000/health
# login JWT puis appel protégé :
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
     -H "Content-Type: application/json" \
     -d '{"username":"admin","password":"..."}' | python -c "import sys,json;print(json.json.loads(sys.stdin.read())['access_token'])")
curl -X POST http://localhost:8000/predict -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"complaints":[{"id":"T1","text":"fraud on my card"}]}'
# ou accès machine via clé API :
curl -X POST http://localhost:8000/analyze -H "X-API-Key: $env:PREDICTION_API_KEY" \
     -F "file=@ma_reclamations.csv"

# ── MLflow registry (dans le conteneur) ────────────────
docker compose exec mlflow python scripts/register_model.py \
     /app/data/raw/demo_complaints.csv --label-col issue
docker compose exec mlflow python scripts/promote_model.py --list
docker compose exec mlflow python scripts/promote_model.py --to Production
docker compose exec mlflow python scripts/promote_model.py --rollback

# ── Détection de dérive ────────────────────────────────
python scripts/monitor_drift.py --simulate
python scripts/monitor_drift.py --reference data/processed/reference.csv \
     --current data/processed/current_drifted.csv

# ── Ground truth ───────────────────────────────────────
python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv

# ── Prefect (orchestration batch) ──────────────────────
python flows/pipeline.py

# ── DVC ────────────────────────────────────────────────
dvc add data/raw/demo_complaints.csv && dvc push

# ── Feast ──────────────────────────────────────────────
cd feast_repo && python repo.py && feast apply && \
  feast materialize 2020-01-01 2030-01-01

# ── Démo complète scriptée ─────────────────────────────
bash scripts/demo.sh            # ou : echo O | bash scripts/demo.sh
```

---

## 8. Les données

| Fichier | Contenu |
|---|---|
| `data/raw/sample.csv` | fixture de test (2 lignes) |
| `data/raw/demo_complaints.csv` | 400 réclamations synthétiques FR/EN (généré par la démo, tracké par DVC) |
| `data/raw/cfpb_complaints.csv` | **4100 plaintes CFPB réelles** (dataset HF `consumer-finance-complaints`, narratives publiques — non commité, régénérable via `scripts/fetch_cfpb.py`) |
| `data/annotations/labeled.csv` | labels ground truth pour `eval_ground_truth.py` (à créer) |
| `data/processed/predictions.db` | SQLite : historique des prédictions API |
| `data/processed/evaluation/` | `drift_metrics.json`, `drift_report.html`, `ground_truth_metrics.json` |
| `test_reclamations.csv` (Bureau) | 126 lignes de test uploadables dans l'UI |

**Formats acceptés** : CSV, XLSX, JSON — colonnes `text`/`product`/`date`
requis, `issue`/`company` optionnels (alias FR/EN reconnus).

---

## 9. Limites connues et points de soutenance

### Limites honnêtes (à assumer devant le jury)

1. ~~API sert le modèle local~~ **Résolu** : l'API télécharge l'artefact du
   registry MLflow Production (`mlflow.artifacts.download_artifacts` +
   `joblib.load`, fallback `models/` local si indisponible). Vérifié :
   `GET /model` → `{"version":"mlflow-v5","source":"mlflow-registry"}`.
2. **Clustering API = KMeans+TF-IDF** (fallback) ; BERTopic complet nécessite
   sentence-transformers/torch — trop lourd pour l'image allégée. Streamlit
   utilise BERTopic quand les deps sont installées.
3. **GitHub Actions / K8s / Terraform / Poetry** : configurations validées
   mais non exécutées (binaires/repo distant absents).
4. **Evidently local** : conflit pydantic 2.12 → fallback scipy ou conteneur.
5. **Confiances basses sur petits datasets** : normal avec peu d'exemples
   par classe ; le seuil 0.6 flagge « à relire ».
6. **Clé Groq exposée une fois** dans un diff → à régénérer (console.groq.com).

### Forces à mettre en avant

- Hybride ML + règles pour l'urgence (explicable, jamais de downgrade).
- `issue` jamais en feature (fuite de données évitée).
- Human-in-the-loop : validation obligatoire avant export.
- PII masquées (Presidio) + traçabilité `pii_types` (RGPD).
- API key + SQLite avec version modèle (auditabilité).
- Registry avec promotion/rollback testés.
- Dérive simulée + ground truth différé (vraies labels).

---

## 10. FAQ jury

**Pourquoi TF-IDF avant DistilBERT ?**
Baseline rapide, peu de données, interprétable ; DistilBERT en option quand
plus de données/GPU — comparés dans `evaluate.py`.

**Pourquoi pas un LLM pour tout classifier ?**
Coût, latence, non-déterminisme ; le LLM est réservé aux recommandations
rédigées, pas à la classification en masse.

**Pourquoi HDBSCAN/BERTopic ?**
Clusters de densité sans fixer k, gère les sujets émergents ; repli KMeans
si indisponible.

**Que se passe-t-il si l'API LLM tombe ?**
`recommend_for_theme` retry ×2 puis erreur capturée **par thème** — les
autres thèmes continuent, erreur affichée dans le rapport.

**Et les données personnelles ?**
Presidio masque emails/téléphones/cartes avant toute analyse ou appel LLM ;
`pii_types` conservé pour audit.

**Le score de priorité est-il objectif ?**
Formule simple et bornée [0.5,2] sur la tendance ; normalisée par rapport au
plus gros thème — à présenter comme un **tri d'aide à la décision**, pas une
vérité absolue.

**Comment le modèle est-il déployé ?**
Registry MLflow : chaque version a un stage (Staging→Production→Archived) ;
rollback = re-promotion de la version précédente. L'API charge le modèle
local pour la démo ; le branchement registry est prévu (K8s/CD).

**C'est reproductible ?**
`SEED=42` partout, seeds UMAP/HDBSCAN/KMeans fixés, split stratifié, DVC
pour les données, MLflow pour les expériences.
