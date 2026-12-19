# Complaints → fichier CSV d'annotation manuelle de l'urgence.
# Usage : python scripts/make_annotations.py data/processed/complaints.parquet --n 150

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loader import load_complaints
from src.preprocess import preprocess
from src.urgency import make_annotation_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Génère un fichier d'annotation d'urgence.")
    ap.add_argument("input", help="CSV/Excel/JSON de réclamations (ou parquet traité)")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="data/annotations/urgency_annotations.csv")
    ap.add_argument("--no-anonymize", action="store_true")
    args = ap.parse_args()

    path = Path(args.input)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if "clean_text" not in df.columns:
            df = preprocess(df, anonymize=not args.no_anonymize)
    else:
        df = load_complaints(path)
        df = preprocess(df, anonymize=not args.no_anonymize)

    make_annotation_file(df, args.out, n=args.n)
    print(f"Fichier d'annotation créé : {args.out} ({min(args.n, len(df))} lignes).")
    print("Remplissez la colonne 'urgency' avec high / medium / low, puis ré-importez.")


if __name__ == "__main__":
    main()
