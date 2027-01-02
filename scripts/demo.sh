#!/usr/bin/env bash
# =====================================================================
# ComplaintIQ — Démo MLOps complète
#
# Enchaîne : stack Docker → données → train → MLflow Registry →
# promotion → prédiction API → monitoring dérive.
#
# Usage :  bash scripts/demo.sh
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1   # évite la conversion /app → C:/Program Files/Git/app sous Git Bash
REPO_W="$(pwd -W 2>/dev/null || pwd)"  # chemin Windows pour -v sous Git Bash

API_KEY="${PREDICTION_API_KEY:?Définir PREDICTION_API_KEY dans .env}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
DATA="${1:-data/raw/sample.csv}"

echo "============================================================"
echo " ComplaintIQ — Démo MLOps"
echo "============================================================"

# ------------------------------------------------------- 0. stack Docker
echo; echo "[0/6] Vérification de la stack Docker..."
if ! docker compose ps --status running --services 2>/dev/null | grep -q api; then
    echo "  → docker compose up -d --build"
    docker compose up -d --build
fi
for i in $(seq 1 30); do
    curl -sf http://localhost:8000/health >/dev/null && break
    sleep 2
done
curl -sf http://localhost:8000/health && echo "  → API OK"
curl -sf -o /dev/null http://localhost:5000 && echo "  → MLflow OK"

# ------------------------------------------------------- 1. données
# sample.csv est une fixture de 2 lignes : on exige au moins 100 lignes
if [ ! -f "$DATA" ] || [ "$(wc -l < "$DATA")" -lt 100 ]; then
    echo; echo "[1/6] Génération d'un échantillon synthétique (fichier trop petit ou absent)..."
    python - <<'PY'
import pandas as pd, pathlib
pathlib.Path("data/raw").mkdir(parents=True, exist_ok=True)
themes = {
    "Billing": ["charged twice", "unexpected fee", "wrong amount billed"],
    "Fraud": ["unauthorized transaction", "stolen card fraud", "account hacked"],
    "Mortgage": ["escrow miscalculation", "payment not applied", "loan error"],
    "Service": ["rude representative", "never called back", "long wait times"],
}
rows = []
for i in range(400):
    lab = list(themes)[i % 4]
    txt = f"{lab.lower()} issue: {themes[lab][i % 3]} #{i}"
    rows.append({"Consumer complaint narrative": txt,
                 "Product": ["Credit card","Mortgage","Checking or savings account","Debt collection"][i % 4],
                 "Date received": f"2025-{(i % 12)+1:02d}-{(i % 28)+1:02d}",
                 "Issue": lab})
pd.DataFrame(rows).to_csv("data/raw/demo_complaints.csv", index=False)
print("  -> data/raw/demo_complaints.csv")
PY
    DATA="data/raw/demo_complaints.csv"
else
    echo "[1/6] Données : $DATA"
fi

# ------------------------------------------------- 2. train + register
# Les scripts Python tournent dans le conteneur MLflow (mlflow + pandas +
# sklearn déjà installés) avec le repo monté — pas besoin d'installer
# mlflow/evidently en local (problème de wheels sous Python 3.14).
NET="${COMPOSE_PROJECT_NAME:-complaintiq}_default"
MLFLOW_IMG="${COMPOSE_PROJECT_NAME:-complaintiq}-mlflow"

run_ml() {  # run_ml <script> [args...]  — execute dans le conteneur mlflow
    docker run --rm --network "$NET" \
        -v "$REPO_W:/app" -w /app \
        -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
        -e PYTHONPATH=/app \
        "$MLFLOW_IMG" python "$@"
}

echo; echo "[2/6] Entraînement + enregistrement MLflow Registry..."
run_ml scripts/register_model.py "$DATA" --label-col issue || \
    run_ml scripts/register_model.py "$DATA" --label-col Issue

echo; echo "  Versions enregistrées :"
run_ml scripts/promote_model.py --list || true

# ------------------------------------------------------- 3. promotion
read -r -p "  Promouvoir la dernière version en Production ? [O/n] " ans
if [ "${ans:-O}" != "n" ] && [ "${ans:-O}" != "N" ]; then
    run_ml scripts/promote_model.py --to Production
fi

# ------------------------------------------------------- 4. prédictions
# L'API charge le modèle depuis models/ (monté) ou le registry.
# Pour servir la version MLflow Production : copier l'artefact localement.
echo; echo "[4/6] Prédictions via l'API (clé: $API_KEY)..."
curl -s -X POST http://localhost:8000/predict \
    -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
    -d '{"complaints":[
        {"id":"CMP-DEMO-1","text":"unauthorized transaction fraud, I will hire a lawyer"},
        {"id":"CMP-DEMO-2","text":"question about my monthly statement fee"},
        {"id":"CMP-DEMO-3","text":"escrow payment not applied for 6 months $25000"}]}' \
    | python -m json.tool

echo "  Historique persisté (SQLite) :"
curl -s -H "X-API-Key: $API_KEY" "http://localhost:8000/predictions?limit=3" \
    | python -m json.tool | head -30

# ------------------------------------------------------- 5. dérive
# Prépare un CSV de référence puis simule une dérive
python - <<'PY'
import pandas as pd, pathlib
src = pathlib.Path("data/raw/demo_complaints.csv")
if not src.exists():
    src = pathlib.Path("data/raw/sample.csv")
df = pd.read_csv(src).head(300)
text_col = "Consumer complaint narrative" if "Consumer complaint narrative" in df.columns else "text"
df["clean_text"] = df[text_col].astype(str)
df.to_csv("data/processed/reference.csv", index=False)

# Dérive synthétique : 30 % de textes étrangers + produits permutés
rng = __import__("numpy").random.default_rng(42)
cur = df.copy()
foreign = ["My package never arrived and tracking shows no movement.",
           "The software license expired and support refuses renewal.",
           "I was charged twice for the same subscription.",
           "Delivery driver left my order at the wrong address."]
mask = rng.random(len(cur)) < 0.3
cur.loc[mask, "clean_text"] = [foreign[i % 4] for i in range(mask.sum())]
if "Product" in cur.columns:
    cur["Product"] = rng.permutation(cur["Product"].values)
cur.to_csv("data/processed/current_drifted.csv", index=False)
print("  -> reference.csv + current_drifted.csv prêts")
PY

echo; echo "[5/6] Détection de dérive (Evidently ou fallback scipy)..."
run_ml scripts/monitor_drift.py \
    --reference data/processed/reference.csv \
    --current data/processed/current_drifted.csv

echo "  Sorties : data/processed/evaluation/drift_metrics.json"
echo "            data/processed/evaluation/drift_report.html (si evidently dispo)"

# ------------------------------------------------------- 6. ground truth
echo; echo "[6/6] Évaluation ground truth (quand les labels arrivent)..."
echo "  Créez data/annotations/labeled.csv avec colonnes : id,true_category[,true_urgency]"
echo "  Puis : python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv"

echo
echo "============================================================"
echo " Démo terminée. Récapitulatif des interfaces :"
echo "   API        http://localhost:8000/docs"
echo "   MLflow     http://localhost:5000"
echo "   Grafana    http://localhost:3000  (admin/admin)"
echo "   Prometheus http://localhost:9090"
echo "============================================================"
