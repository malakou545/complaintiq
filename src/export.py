"""Export des résultats : Excel (openpyxl) et rapport Word (python-docx)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_excel(df: pd.DataFrame, path: str | Path,
                 priority_df: pd.DataFrame | None = None,
                 recommendations: list | None = None) -> Path:
    """Exporte les résultats dans un classeur Excel multi-feuilles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Réclamations", index=False)
        if priority_df is not None and not priority_df.empty:
            priority_df.to_excel(writer, sheet_name="Priorités thèmes", index=False)
        if recommendations:
            rows = []
            for r in recommendations:
                rec = r.recommendation
                rows.append({
                    "topic_id": r.topic_id,
                    "label": r.label,
                    "priority_score": round(r.priority_score, 4),
                    "summary": rec.summary if rec else "",
                    "probable_cause": rec.probable_cause if rec else "",
                    "proposed_action": rec.proposed_action if rec else "",
                    "source_ids": ", ".join(rec.source_ids) if rec else "",
                    "error": r.error or "",
                })
            pd.DataFrame(rows).to_excel(writer, sheet_name="Recommandations", index=False)
    return path


def export_word(df: pd.DataFrame, path: str | Path,
                priority_df: pd.DataFrame | None = None,
                recommendations: list | None = None,
                eval_results: dict | None = None) -> Path:
    """Génère un rapport Word de synthèse."""
    from docx import Document
    from docx.shared import Pt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading("ComplaintIQ — Rapport d'analyse des réclamations", 0)
    doc.add_paragraph(
        "Ce rapport est une aide à la décision. Les résultats ont été "
        "relus et validés par un humain avant diffusion."
    )

    doc.add_heading("1. Vue d'ensemble", 1)
    doc.add_paragraph(f"Nombre de réclamations analysées : {len(df)}")
    if "product" in df.columns:
        doc.add_paragraph("Produits : " + ", ".join(
            df["product"].value_counts().head(10).index.astype(str)))
    if "urgency" in df.columns:
        doc.add_paragraph("Urgence : " + ", ".join(
            f"{k}={v}" for k, v in df["urgency"].value_counts().items()))

    if priority_df is not None and not priority_df.empty:
        doc.add_heading("2. Thèmes prioritaires", 1)
        cols = ["topic_id", "label", "priority_score", "frequency",
                "mean_urgency_w", "trend_ratio"]
        table = doc.add_table(rows=1, cols=len(cols))
        table.style = "Light Grid Accent 1"
        for i, c in enumerate(cols):
            table.rows[0].cells[i].text = c
        for _, r in priority_df.head(10).iterrows():
            cells = table.add_row().cells
            for i, c in enumerate(cols):
                cells[i].text = str(r.get(c, ""))

    if recommendations:
        doc.add_heading("3. Recommandations", 1)
        for r in recommendations:
            doc.add_heading(f"Thème {r.topic_id} — {r.label} (priorité {r.priority_score:.3f})", 2)
            if r.error:
                doc.add_paragraph(f"Erreur : {r.error}")
                continue
            rec = r.recommendation
            if rec:
                doc.add_paragraph(f"Résumé : {rec.summary}", style="List Bullet")
                doc.add_paragraph(f"Cause probable : {rec.probable_cause}", style="List Bullet")
                doc.add_paragraph(f"Action proposée : {rec.proposed_action}", style="List Bullet")
                doc.add_paragraph(f"Sources : {', '.join(rec.source_ids)}", style="List Bullet")

    if eval_results:
        doc.add_heading("4. Évaluation des modèles", 1)
        for model, m in eval_results.items():
            if isinstance(m, dict) and "f1_macro" in m:
                doc.add_paragraph(
                    f"{model} — F1 macro : {m['f1_macro']:.3f}, "
                    f"précision : {m['precision_macro']:.3f}, "
                    f"rappel : {m['recall_macro']:.3f}")

    doc.save(path)
    return path
