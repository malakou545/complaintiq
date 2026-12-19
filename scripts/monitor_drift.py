# Surveillance qualité ML : dérive des données (Evidently) + évaluation
# lorsque les véritables réponses (ground truth) deviennent disponibles.
#
# Usage :
#   python scripts/monitor_drift.py --reference data/processed/reference.csv \
#       --current data/processed/current.csv
#   python scripts/monitor_drift.py --simulate   # génère une dérive synthétique
#   python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv
#
# Sorties : data/processed/evaluation/drift_report.html + drift_metrics.json

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT_DIR = Path("data/processed/evaluation")


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features simples pour la détection de dérive (pas de PII)."""
    text = df.get("clean_text", df.get("text", pd.Series([""] * len(df)))).astype(str)
    return pd.DataFrame({
        "text_len": text.str.len(),
        "n_words": text.str.split().str.len(),
        "n_digits": text.str.count(r"\d"),
        "has_dollar": text.str.contains(r"\$", regex=True).astype(int),
        "product": df.get("product", pd.Series(["Unknown"] * len(df))).astype(str),
    })


def _fallback_drift(ref_feat: pd.DataFrame, cur_feat: pd.DataFrame) -> dict:
    """Détection de dérive sans Evidently : test de Kolmogorov-Smirnov
    (colonnes numériques) + chi-deux (catégorielles) via scipy."""
    from scipy import stats

    drifted = []
    alpha = 0.05
    for col in ref_feat.columns:
        r, c = ref_feat[col].dropna(), cur_feat[col].dropna()
        if r.empty or c.empty:
            continue
        if pd.api.types.is_numeric_dtype(r) and pd.api.types.is_numeric_dtype(c):
            stat, p = stats.ks_2samp(r, c)
            test = "ks_2samp"
        else:
            # chi-deux sur les fréquences des modalités
            cats = sorted(set(r.astype(str)) | set(c.astype(str)))
            obs_r = r.astype(str).value_counts().reindex(cats, fill_value=0).values
            obs_c = c.astype(str).value_counts().reindex(cats, fill_value=0).values
            if obs_r.sum() == 0 or obs_c.sum() == 0:
                continue
            try:
                stat, p, _, _ = stats.chi2_contingency([obs_r, obs_c])
            except ValueError:
                continue
            test = "chi2"
        if p < alpha:
            drifted.append({"column": col, "test": test,
                            "statistic": float(stat), "p_value": float(p)})
    return {"drift_detected": len(drifted) > 0, "drifted_columns": drifted,
            "method": "scipy-fallback (evidently absent)",
            "report_html": None}


def run_drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                     out_dir: Path = OUT_DIR) -> dict:
    """Rapport Evidently DataDrift + sauvegarde HTML + métriques JSON.

    Si Evidently est indisponible, retombe sur un test KS/chi2 (scipy).
    """
    ref_feat = extract_features(reference)
    cur_feat = extract_features(current)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # evidently >=0.7 a déplacé l'API classique sous evidently.legacy
        try:
            from evidently.legacy.report import Report
            from evidently.legacy.metric_preset import DataDriftPreset
        except ImportError:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset
    except ImportError:
        summary = _fallback_drift(ref_feat, cur_feat)
        summary.update({"n_reference": len(ref_feat), "n_current": len(cur_feat)})
        with open(out_dir / "drift_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_feat, current_data=cur_feat)

    html_path = out_dir / "drift_report.html"
    report.save_html(str(html_path))

    # Résumé des colonnes en dérive
    report_dict = report.as_dict()
    drifted = []
    for m in report_dict.get("metrics", []):
        m_result = m.get("result", {}) or {}
        # evidently >=0.7 : métrique "DataDriftTable" ; <=0.6 : "data_drift"
        for col, stats in (m_result.get("drift_by_columns") or {}).items():
            if stats.get("drift_detected"):
                drifted.append({
                    "column": col,
                    "statistic": stats.get("stattest") or stats.get("drift_score"),
                    "p_value": stats.get("pvalue") or stats.get("p_value"),
                })
    summary = {"n_reference": len(ref_feat), "n_current": len(cur_feat),
               "drift_detected": len(drifted) > 0, "drifted_columns": drifted,
               "report_html": str(html_path)}
    with open(out_dir / "drift_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def simulate_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Simule une dérive réaliste pour la démo :
    - 30% des textes remplacés par des templates d'un autre domaine
    - produits permutés aléatoirement
    - pics de longueur (textes plus longs)
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    text_col = "clean_text" if "clean_text" in out.columns else "text"
    n = len(out)

    foreign = [
        "My package never arrived and tracking shows no movement for weeks.",
        "The software license expired and support refuses to renew it.",
        "I was charged twice for the same subscription this billing cycle.",
        "Delivery driver left my order at the wrong address again.",
    ]
    mask = rng.random(n) < 0.3
    out.loc[mask, text_col] = [foreign[i % len(foreign)] for i in range(mask.sum())]

    if "product" in out.columns:
        perm = rng.permutation(out["product"].values)
        out["product"] = perm

    # Allonge les textes restants
    long_mask = ~mask & (rng.random(n) < 0.2)
    out.loc[long_mask, text_col] = (
        out.loc[long_mask, text_col].astype(str)
        + " " + "additional complaint details. " * 20)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Monitoring dérive + ground truth.")
    ap.add_argument("--reference", help="CSV de référence (train/production)")
    ap.add_argument("--current", help="CSV de la fenêtre courante")
    ap.add_argument("--simulate", action="store_true",
                    help="Simule une dérive à partir de --reference")
    args = ap.parse_args()

    if args.simulate:
        if not args.reference:
            sys.exit("--reference requis avec --simulate")
        ref = pd.read_csv(args.reference)
        cur = simulate_drift(ref)
        summary = run_drift_report(ref, cur)
    elif args.reference and args.current:
        summary = run_drift_report(pd.read_csv(args.reference),
                                   pd.read_csv(args.current))
    else:
        ap.print_help()
        return

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
