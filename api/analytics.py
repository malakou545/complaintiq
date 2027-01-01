"""Tableaux de bord Manager : agrégats sur les réclamations.

Aucune donnée personnelle n'est exposée : uniquement des comptages,
des moyennes et des catégories (texte jamais renvoyé).
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from api import db as store

log = logging.getLogger(__name__)

URGENCY_WEIGHT = {"high": 3.0, "medium": 2.0, "low": 1.0}


def _parse_ts(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None


def _since(days: int) -> str | None:
    if days <= 0:
        return None
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def dashboard(days: int = 30) -> dict:
    """Agrégats pour la page Pilotage. ``days<=0`` = toute la période."""
    since = _since(days)
    complaints = store.analytics_rows(since)
    events = store.resolution_events(since)
    ratings = store.rating_stats(since)

    # --- KPI ---
    by_status = Counter(c["status"] for c in complaints)
    open_count = by_status.get("new", 0) + by_status.get("in_progress", 0)
    resolved_count = by_status.get("resolved", 0) + by_status.get("closed", 0)
    escalated = sum(1 for c in complaints if c.get("escalated"))

    # délai moyen de résolution : 1er événement resolved/closed - created_at
    created = {c["id"]: _parse_ts(c["created_at"]) for c in complaints}
    delays = []
    seen: set[str] = set()
    for e in sorted(events, key=lambda e: e["created_at"]):
        if e["complaint_id"] in seen:
            continue
        seen.add(e["complaint_id"])
        t0, t1 = created.get(e["complaint_id"]), _parse_ts(e["created_at"])
        if t0 and t1:
            delays.append((t1 - t0).total_seconds() / 3600.0)
    avg_hours = round(sum(delays) / len(delays), 1) if delays else None

    # --- série temporelle (par jour de dépôt) ---
    per_day: Counter[str] = Counter()
    for c in complaints:
        d = (c["created_at"] or "")[:10]
        if d:
            per_day[d] += 1
    series = [{"date": d, "count": n} for d, n in sorted(per_day.items())]

    # --- répartition catégorie / urgence ---
    by_cat = Counter(c.get("category") or "Non classé" for c in complaints)
    by_urg = Counter(c.get("urgency") or "inconnue" for c in complaints)

    # --- thèmes prioritaires : volume × urgence moyenne ---
    theme_agg: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "urg_sum": 0.0})
    for c in complaints:
        label = c.get("category") or "Non classé"
        theme_agg[label]["count"] += 1
        theme_agg[label]["urg_sum"] += c.get("urgency_score") or URGENCY_WEIGHT.get(
            c.get("urgency"), 0.0)
    themes = []
    for k, v in theme_agg.items():
        avg_u = round(v["urg_sum"] / v["count"], 2)
        themes.append({"label": k, "count": v["count"], "avg_urgency": avg_u,
                       "score": round(v["count"] * avg_u, 1)})
    themes.sort(key=lambda t: t["score"], reverse=True)
    themes = themes[:8]

    return {
        "period_days": days,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kpis": {
            "total": len(complaints),
            "open": open_count,
            "resolved": resolved_count,
            "escalated": escalated,
            "avg_resolution_hours": avg_hours,
            "avg_rating": round(ratings["avg_rating"], 2)
            if ratings["avg_rating"] is not None else None,
            "ratings_count": ratings["count"],
        },
        "series": series,
        "by_category": [{"category": k, "count": n}
                        for k, n in by_cat.most_common()],
        "by_urgency": [{"urgency": k, "count": n}
                       for k, n in by_urg.most_common()],
        "themes": themes,
    }


_RECO_CACHE: dict = {"at": 0.0, "data": None}
_RECO_TTL = 900.0  # 15 min


def theme_recommendations(days: int = 30) -> dict:
    """Recommandations LLM pour les 3 thèmes prioritaires.

    Uniquement sur les textes ANONYMISÉS. Retourne ``available=False``
    si aucune clé LLM n'est configurée.
    """
    import time
    from types import SimpleNamespace

    now = time.time()
    if _RECO_CACHE["data"] is not None and now - _RECO_CACHE["at"] < _RECO_TTL:
        return _RECO_CACHE["data"]

    try:
        from src import recommend
        recommend._client()  # vérifie qu'une clé LLM est configurée
    except Exception:
        log.exception("clé LLM indisponible pour les recommandations")
        out = {"available": False,
               "reason": "Aucune clé LLM (ANTHROPIC_API_KEY / GROQ_API_KEY)"}
        _RECO_CACHE.update(at=now, data=out)
        return out

    d = dashboard(days)
    samples = store.anonymized_samples(200)
    items = []
    for i, t in enumerate(d["themes"][:3]):
        examples = [{"id": s["id"], "text": s["text"]} for s in samples
                    if (s.get("category") or "Non classé") == t["label"]][:12]
        theme = SimpleNamespace(topic_id=i, label=t["label"],
                                priority_score=t["score"], keywords=[],
                                examples=examples)
        try:
            reports = recommend.generate_recommendations([theme], top_n=1)
            rep = reports[0].recommendation if reports else None
            items.append({
                "label": t["label"], "count": t["count"],
                "score": t["score"],
                "summary": rep.summary if rep else None,
                "probable_cause": rep.probable_cause if rep else None,
                "proposed_action": rep.proposed_action if rep else None,
                "error": reports[0].error if reports and reports[0].error else None,
            })
        except Exception:
            log.exception("recommandation impossible pour le thème %s",
                          t["label"])
            items.append({"label": t["label"], "count": t["count"],
                          "score": t["score"], "error": "génération impossible"})
    out = {"available": True, "items": items}
    _RECO_CACHE.update(at=now, data=out)
    return out


def report_pdf(days: int = 30) -> bytes:
    """Raphaute PDF (matplotlib) — agrégats uniquement, aucune PII."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = dashboard(days)
    k = d["kpis"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"ComplaintIQ — rapport pilotage ({d['period_days']} j)",
                 fontsize=14, fontweight="bold")

    ax = axes[0][0]
    ax.axis("off")
    lines = [
        f"Période : {d['period_days']} derniers jours",
        f"Total réclamations : {k['total']}",
        f"Ouvertes : {k['open']}   Résolues : {k['resolved']}",
        f"Escaladées : {k['escalated']}",
        f"Délai moyen de résolution : "
        f"{k['avg_resolution_hours']} h" if k["avg_resolution_hours"] is not None
        else "Délai moyen : —",
        f"Note moyenne client : {k['avg_rating']}/5"
        if k["avg_rating"] is not None else "Note moyenne : —",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), va="top", fontsize=11,
            family="monospace")

    ax = axes[0][1]
    if d["series"]:
        ax.plot([s["date"] for s in d["series"]],
                [s["count"] for s in d["series"]], marker="o", ms=3)
        ax.set_title("Volume par jour")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    else:
        ax.text(0.5, 0.5, "Aucune donnée", ha="center", va="center")
        ax.set_title("Volume par jour")

    ax = axes[1][0]
    if d["by_category"]:
        cats = d["by_category"][:8]
        ax.barh([c["category"][:22] for c in cats][::-1],
                [c["count"] for c in cats][::-1])
        ax.set_title("Répartition par catégorie")
    else:
        ax.text(0.5, 0.5, "Aucune donnée", ha="center", va="center")
        ax.set_title("Catégories")

    ax = axes[1][1]
    if d["by_urgency"]:
        order = ["high", "medium", "low"]
        vals = {u["urgency"]: u["count"] for u in d["by_urgency"]}
        present = [u for u in order if u in vals] + \
            [u for u in vals if u not in order]
        ax.bar(present, [vals[u] for u in present],
               color=["#ef4444", "#f59e0b", "#22d3ee", "#64748b"])
        ax.set_title("Répartition par urgence")
    else:
        ax.text(0.5, 0.5, "Aucune donnée", ha="center", va="center")
        ax.set_title("Urgence")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()
