"""ComplaintIQ — application Streamlit d'analyse des réclamations clients.

Lancer : streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.classify import BaselineClassifier, TransformerClassifier, CONFIDENCE_THRESHOLD
from src.cluster import TopicClusterer
from src.export import export_excel, export_word
from src.loader import InvalidFileError, load_complaints
from src.preprocess import preprocess
from src.priority import compute_theme_priorities, to_theme_priorities
from src.recommend import generate_recommendations
from src.urgency import UrgencyModel, make_annotation_file

st.set_page_config(page_title="ComplaintIQ", layout="wide")
st.title("ComplaintIQ — Analyse intelligente des réclamations")
st.warning(
    "⚠️ Ces résultats sont une **aide à la décision** : toutes les catégories, "
    "niveaux d'urgence et recommandations doivent être **relus et validés par "
    "un humain** avant toute action."
)

SEED = 42
DATA_DIR = Path("data")
MODEL_DIR = Path("models")


# ---------------------------------------------------------------- session state

def _init_state():
    st.session_state.setdefault("df_raw", None)
    st.session_state.setdefault("df_proc", None)
    st.session_state.setdefault("category_model", None)
    st.session_state.setdefault("urgency_model", None)
    st.session_state.setdefault("urgency_trained", False)
    st.session_state.setdefault("topics", None)
    st.session_state.setdefault("priority_df", None)
    st.session_state.setdefault("theme_objects", None)
    st.session_state.setdefault("recs", None)
    st.session_state.setdefault("validated", False)


_init_state()
S = st.session_state


# ------------------------------------------------------------------- helpers

def _require_df():
    if S["df_proc"] is None:
        st.info("Importez d'abord un fichier dans l'onglet **Import**.")
        st.stop()


def _labels_from_categories(df: pd.DataFrame) -> list[str]:
    return sorted(df["pred_category"].dropna().unique().tolist())


# --------------------------------------------------------------------- tabs

tab_import, tab_results, tab_themes, tab_recs, tab_export = st.tabs(
    ["Import", "Résultats", "Thèmes et tendances", "Recommandations", "Export"])

# --------------------------------------------------------------------- IMPORT
with tab_import:
    st.header("1. Import des réclamations")
    c1, c2 = st.columns(2)
    with c1:
        uploaded = st.file_uploader("CSV ou Excel", type=["csv", "xlsx", "xls", "json"])
    with c2:
        use_sample = st.checkbox("Ou échantillon CFPB (5 000–10 000 lignes)", value=False)
        n_sample = st.slider("Taille de l'échantillon", 500, 10000, 8000, 500) if use_sample else 8000

    if st.button("Charger / Analyser", type="primary") and (uploaded or use_sample):
        try:
            if use_sample:
                from src.loader import sample_cfpb
                df = sample_cfpb(n=n_sample, seed=SEED)
                src_name = f"CFPB sample ({len(df)} lignes)"
            else:
                tmp = DATA_DIR / "raw" / uploaded.name
                tmp.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(uploaded.getbuffer())
                df = load_complaints(tmp)
                src_name = uploaded.name
            st.session_state["df_raw"] = df
            S["df_proc"] = preprocess(df, anonymize=True)
            for k in ["topics", "priority_df", "theme_objects", "recs", "validated"]:
                S[k] = None if k != "validated" else False
            st.success(f"{src_name} : {len(df)} réclamations chargées et anonymisées.")
        except InvalidFileError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Erreur de chargement : {e}")

    if S["df_raw"] is not None:
        st.subheader("Aperçu")
        st.dataframe(S["df_proc"][["id", "product", "date", "clean_text"]].head(20),
                     use_container_width=True)
        if "issue" in S["df_proc"].columns:
            st.caption("La colonne `issue` est disponible pour l'entraînement/"
                       "l'évaluation des étiquettes, jamais comme entrée du modèle.")

        st.subheader("Entraînement des modèles")
        tcol = st.selectbox("Colonne d'étiquettes de catégorie",
                            [c for c in ["issue", "category", "label"] if c in S["df_proc"].columns]
                            or ["issue"])
        if st.button("Entraîner catégorisation + urgence"):
            df = S["df_proc"]
            with st.spinner("Catégorisation (baseline TF-IDF)…"):
                from src.classify import prepare_labels
                labeled = prepare_labels(df, label_col=tcol)
                # Split simple : tout le dataset pour l'inférence + holdout pour l'éval
                S["category_model"] = BaselineClassifier().fit(
                    labeled["clean_text"], labeled["label"])
                preds = S["category_model"].predict(labeled["clean_text"], threshold=CONFIDENCE_THRESHOLD)
                df["pred_category"] = [p.label for p in preds]
                df["category_confidence"] = [p.confidence for p in preds]
                df["needs_review"] = [p.review for p in preds]
            with st.spinner("Détection d'urgence…"):
                ann_path = DATA_DIR / "annotations" / "urgency_annotations.csv"
                if ann_path.exists():
                    ann = pd.read_csv(ann_path)
                    ann = ann[ann["urgency"].isin(["high", "medium", "low"])]
                    texts = ann.merge(df[["id", "clean_text"]], on="id", how="left")
                    S["urgency_model"] = UrgencyModel().fit(
                        texts["clean_text"].fillna(""), texts["urgency"])
                    S["urgency_trained"] = True
                else:
                    # Mode non supervisé : règles seules
                    from src.urgency import rule_based_score, score_to_level
                    scores = [rule_based_score(t) for t in df["clean_text"]]
                    df["urgency"] = [score_to_level(s) for s, _ in scores]
                    df["urgency_reasons"] = [r for _, r in scores]
                    S["urgency_trained"] = False
                    st.info("Pas de fichier d'annotation → urgence par règles uniquement. "
                            "Générez-en un ci-dessous pour entraîner le modèle.")
                if S["urgency_trained"]:
                    res = S["urgency_model"].predict(df["clean_text"])
                    df["urgency"] = [r.level for r in res]
                    df["urgency_reasons"] = ["; ".join(r.reasons) for r in res]
            st.success("Modèles entraînés. Passez à l'onglet Résultats.")

        if not (S["df_proc"].get("pred_category") is not None
                or S["df_proc"].get("urgency") is not None):
            st.subheader("Annotation manuelle de l'urgence")
            st.caption("Échantillon de 150 réclamations à annoter (colonne `urgency` : "
                       "high / medium / low). Ré-importez ensuite pour entraîner le modèle.")
            if st.button("Générer le fichier d'annotation"):
                out = DATA_DIR / "annotations" / "urgency_annotations.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                make_annotation_file(S["df_proc"], str(out), n=150, seed=SEED)
                st.success(f"Fichier créé : {out}")


# ----------------------------------------------------------------- RÉSULTATS
with tab_results:
    st.header("2. Résultats par réclamation")
    _require_df()
    df = S["df_proc"]

    if "pred_category" not in df.columns:
        st.info("Entraînez d'abord la catégorisation dans l'onglet Import.")
    else:
        f1, f2, f3 = st.columns(3)
        cats = sorted(df["pred_category"].dropna().unique().tolist())
        cat_sel = f1.multiselect("Catégorie", cats, default=cats)
        urg_sel = f2.multiselect(
            "Urgence", ["high", "medium", "low"],
            default=["high", "medium", "low"]) if "urgency" in df.columns else None
        review_only = f3.checkbox("Uniquement « à relire »")

        view = df.copy()
        if cat_sel:
            view = view[view["pred_category"].isin(cat_sel)]
        if urg_sel and "urgency" in view.columns:
            view = view[view["urgency"].isin(urg_sel)]
        if review_only and "needs_review" in view.columns:
            view = view[view["needs_review"]]

        st.dataframe(view[[c for c in [
            "id", "product", "date", "clean_text", "pred_category",
            "category_confidence", "needs_review", "urgency", "urgency_reasons",
            "topic_id", "topic_label",
        ] if c in view.columns]], use_container_width=True, height=500)
        st.download_button("Exporter l'aperçu CSV", view.to_csv(index=False),
                           "results_preview.csv", "text/csv")

        st.subheader("Correction manuelle")
        st.caption("Corrigez catégorie, urgence ou thème, puis cliquez sur « Valider ». "
                   "Les corrections sont reprises dans l'export.")
        edit_df = view[["id", "pred_category", "urgency", "topic_label"]].copy() \
            if all(c in view.columns for c in ["pred_category", "urgency", "topic_label"]) else None
        if edit_df is not None:
            edited = st.data_editor(
                edit_df,
                column_config={
                    "pred_category": st.column_config.SelectboxColumn(
                        "Catégorie", options=cats + ["Other"]),
                    "urgency": st.column_config.SelectboxColumn(
                        "Urgence", options=["high", "medium", "low"]),
                    "topic_label": st.column_config.TextColumn("Thème"),
                },
                key="corrections",
                hide_index=True,
            )
            if st.button("Valider les corrections"):
                corr = edited.set_index("id")
                for col in ["pred_category", "urgency", "topic_label"]:
                    S["df_proc"].loc[S["df_proc"]["id"].isin(corr.index), col] = \
                        S["df_proc"]["id"].map(corr[col])
                S["validated"] = True
                st.success("Corrections appliquées et validées.")
        else:
            st.info("Lancez le clustering (onglet Thèmes) pour activer la correction de thème.")


# --------------------------------------------------------------------- THÈMES
with tab_themes:
    st.header("3. Thèmes et tendances")
    _require_df()

    if st.button("Lancer le clustering (embeddings + BERTopic)"):
        with st.spinner("Calcul des embeddings et clustering…"):
            clusterer = TopicClusterer(min_topic_size=max(10, len(S["df_proc"]) // 100))
            topics = clusterer.fit_transform(
                S["df_proc"]["clean_text"], df=S["df_proc"], n_examples=3)
            S["theme_objects"] = topics
            # Attribue topic_id / topic_label au DataFrame
            assignments = clusterer.topic_assignments
            S["df_proc"]["topic_id"] = assignments
            label_map = {t.topic_id: t.label for t in topics}
            S["df_proc"]["topic_label"] = [label_map.get(t, "Non classé")
                                           for t in assignments]
            # Priorités
            if "urgency" not in S["df_proc"].columns:
                from src.urgency import rule_based_score, score_to_level
                scores = [rule_based_score(t) for t in S["df_proc"]["clean_text"]]
                S["df_proc"]["urgency"] = [score_to_level(s) for s, _ in scores]
            S["priority_df"] = compute_theme_priorities(S["df_proc"])
        st.success(f"{len(topics)} thèmes détectés.")

    if S["priority_df"] is not None and not S["priority_df"].empty:
        st.subheader("Thèmes prioritaires")
        st.dataframe(S["priority_df"], use_container_width=True)

        st.subheader("Tendance : 3 derniers mois vs 3 mois précédents")
        import plotly.express as px
        trend = S["priority_df"].copy()
        fig = px.bar(trend, x="topic_id", y="trend_ratio",
                     color="priority_score", hover_data=["label", "frequency"],
                     labels={"trend_ratio": "Ratio récent / précédent"})
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Volume par thème")
        fig2 = px.pie(trend, names="topic_id", values="frequency", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Exemples par thème")
        for t in S["theme_objects"][:10]:
            with st.expander(f"Thème {t.topic_id} — {t.label} ({t.size} réclamations)"):
                st.write("**Mots-clés :** " + ", ".join(t.keywords[:10]))
                for ex in t.examples:
                    st.markdown(f"- `{ex['id']}` {ex['text'][:300]}")
    elif S["df_proc"] is not None:
        st.info("Lancez le clustering pour voir les thèmes.")


# --------------------------------------------------------------- RECOMMANDATIONS
with tab_recs:
    st.header("4. Recommandations (LLM)")
    _require_df()

    if S["priority_df"] is None or S["priority_df"].empty:
        st.info("Calculez d'abord les priorités dans l'onglet Thèmes.")
    else:
        st.caption("Un appel Claude par thème prioritaire. La clé API doit être "
                   "dans `.env` (ANTHROPIC_API_KEY ou GROQ_API_KEY). Les ids sources sont vérifiés.")
        top_n = st.slider("Nombre de thèmes recommandés", 1, 5, 3)
        if st.button("Générer les recommandations"):
            themes = to_theme_priorities(S["priority_df"])
            # Attache les exemples de chaque thème pour le prompt
            theme_objs = {t.topic_id: t for t in (S["theme_objects"] or [])}
            for th in themes:
                if th.topic_id in theme_objs:
                    th.examples = theme_objs[th.topic_id].examples
                    th.keywords = theme_objs[th.topic_id].keywords
            with st.spinner("Appels API en cours…"):
                try:
                    S["recs"] = generate_recommendations(
                        themes, df=S["df_proc"], top_n=top_n)
                    st.success("Recommandations générées.")
                except Exception as e:
                    st.error(f"Échec : {e}")

    if S["recs"]:
        for r in S["recs"]:
            with st.expander(f"Thème {r.topic_id} — {r.label} "
                             f"(priorité {r.priority_score:.3f})"):
                if r.error:
                    st.error(r.error)
                elif r.recommendation:
                    rec = r.recommendation
                    st.markdown(f"**Résumé** — {rec.summary}")
                    st.markdown(f"**Cause probable** — {rec.probable_cause}")
                    st.markdown(f"**Action proposée** — {rec.proposed_action}")
                    st.caption(f"Sources : {', '.join(rec.source_ids)} "
                               f"({r.complaints_used} réclamations fournies)")
                else:
                    st.info("Aucune recommandation retournée.")


# --------------------------------------------------------------------- EXPORT
with tab_export:
    st.header("5. Export")
    _require_df()

    if not S["validated"]:
        st.warning("Les corrections n'ont pas été validées. Allez dans l'onglet "
                   "**Résultats** et cliquez sur « Valider les corrections » "
                   "avant d'exporter.")
    else:
        st.success("Données validées par l'utilisateur — export autorisé.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Exporter Excel"):
            out = export_excel(
                S["df_proc"], DATA_DIR / "processed" / "complaintiq_results.xlsx",
                priority_df=S["priority_df"], recommendations=S["recs"])
            st.success(f"Excel : {out}")
    with c2:
        if st.button("Exporter rapport Word"):
            eval_path = DATA_DIR / "processed" / "evaluation" / "classification_metrics.json"
            eval_res = None
            if eval_path.exists():
                import json
                eval_res = json.loads(eval_path.read_text(encoding="utf-8"))
            out = export_word(
                S["df_proc"], DATA_DIR / "processed" / "complaintiq_report.docx",
                priority_df=S["priority_df"], recommendations=S["recs"],
                eval_results=eval_res)
            st.success(f"Word : {out}")

    st.subheader("Téléchargements")
    excel_path = DATA_DIR / "processed" / "complaintiq_results.xlsx"
    word_path = DATA_DIR / "processed" / "complaintiq_report.docx"
    if excel_path.exists():
        st.download_button("Télécharger Excel", excel_path.read_bytes(),
                           excel_path.name,
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if word_path.exists():
        st.download_button("Télécharger Word", word_path.read_bytes(),
                           word_path.name,
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
