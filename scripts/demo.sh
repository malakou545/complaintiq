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

API_KEY="${PREDICTION_API_KEY:-changeme}"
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
if [ ! -f "$DATA" ]; then
    echo; echo "[1/6] Génération d'un échantillon synthétique..."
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
print("  → data/raw/demo_complaints.csv")
PY
    DATA="data/raw/demo_complaints.csv"
else
    echo "[1/6] Données : $DATA"
fi

# ------------------------------------------------- 2. train + register
# mlflow doit être dispo en local pour parler au serveur :5000
if ! python -c "import mlflow" 2>/dev/null; then
    echo "  → installation de mlflow (client)..."
    pip install -q "mlflow>=2.12,<3"
fi

echo; echo "[2/6] Entraînement + enregistrement MLflow Registry..."
python scripts/register_model.py "$DATA" --label-col Issue || \
    python scripts/register_model.py "$DATA" --label-col issue

echo; echo "  Versions enregistrées :"
python scripts/promote_model.py --list || true

# ------------------------------------------------------- 3. promotion
read -r -p "  Promouvoir la dernière version en Production ? [O/n] " ans
if [ "${ans:-O}" != "n" ] && [ "${ans:-O}" != "N" ]; then
    python scripts/promote_model.py --to Production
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
import pandas as pd, pathlib, sys
sys.path.insert(0, ".")
try:
    from scripts.monitor_drift import extract_features, simulate_drift
except Exception:
    simulate_drift = None
src = pathlib.Path("data/raw/demo_complaints.csv")
if not src.exists():
    src = pathlib.Path("data/raw/sample.csv")
df = pd.read_csv(src).head(300)
df["clean_text"] = df.get("Consumer complaint narrative", df.get("text", ""))
df.to_csv("data/processed/reference.csv", index=False)
if simulate_drift is not None:
    cur = simulate_drift(df)
    cur.to_csv("data/processed/current_drifted.csv", index=False)
    print("  → reference.csv + current_drifted.csv prêts")
PY

echo; echo "[5/6] Détection de dérive (Evidently)..."
python scripts/monitor_drift.py \
    --reference data/processed/reference.csv \
    --current data/processed/current_drifted.csv || \
echo "  (evidently non installé : pip install evidently)"

echo "  Rapport : data/processed/evaluation/drift_report.html"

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
