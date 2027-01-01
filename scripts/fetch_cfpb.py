"""Téléchantillonne le CFPB Consumer Complaint Database (vraies données).

Source : miroir Hugging Face ``BEE-spoke-data/consumer-finance-complaints``
(config ``has-text``, 1,69M lignes avec narratives). Le CFPB a retiré les
narratives de son API publique en 2026 — ce miroir CC0 est la source
la plus propre disponible.

L'API datasets-server pagine par blocs de 100 lignes ; on tire des offsets
aléatoires sur l'ensemble pour un échantillon diversifié (dates, produits).

Usage : python scripts/fetch_cfpb.py [--n 5000] [--out data/raw/cfpb_complaints.csv]
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent))

DATASET = "BEE-spoke-data/consumer-finance-complaints"
CONFIG = "has-text"
SPLIT = "train"
TOTAL_ROWS = 1_689_573
API = "https://datasets-server.huggingface.co/rows"
PAGE = 100

# Colonnes du miroir → noms attendus par load_complaints.
KEEP = {
    "Date received": "Date received",
    "Product": "Product",
    "Issue": "Issue",
    "Company": "Company",
    "Consumer complaint narrative": "Consumer complaint narrative",
}


def fetch_page(offset: int, length: int = PAGE, retries: int = 3) -> list[dict]:
    params = {"dataset": DATASET, "config": CONFIG, "split": SPLIT,
              "offset": offset, "length": length}
    for attempt in range(retries):
        try:
            r = requests.get(API, params=params, timeout=120)
            r.raise_for_status()
            return [row["row"] for row in r.json().get("rows", [])]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", default="data/raw/cfpb_complaints.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    n_pages = (args.n + PAGE - 1) // PAGE
    # offsets aléatoires sans recouvrement approximatif
    offsets = sorted(rng.sample(range(TOTAL_ROWS - PAGE), n_pages))

    print(f"Échantillonnage de {args.n} réclamations CFPB "
          f"({n_pages} pages de {PAGE})…")
    rows: list[dict] = []
    for i, off in enumerate(offsets):
        try:
            rows.extend(fetch_page(off))
        except Exception as exc:
            log.exception("page %d/%d (offset %d) en échec", i + 1, n_pages, off)
            print(f"  page {i + 1}/{n_pages} (offset {off}) : {exc} — ignorée")
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n_pages} pages, {len(rows)} lignes…")
        time.sleep(0.3)  # politesse envers le serveur

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("Aucune ligne récupérée.")

    df = df.rename(columns={k: v for k, v in KEEP.items() if k in df.columns})
    df = df[[c for c in KEEP.values() if c in df.columns]]
    df = df.dropna(subset=["Consumer complaint narrative"])
    df = df[df["Consumer complaint narrative"].astype(str).str.strip() != ""]
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Sauvegardé : {args.out} ({len(df)} lignes)")
    print(df["Product"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
