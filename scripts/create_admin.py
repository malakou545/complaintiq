#!/usr/bin/env python
"""Créer ou promouvoir un compte admin (CLI).

Usage :
    python scripts/create_admin.py --username admin --password 'motdepasse-fort'

Le mot de passe peut aussi être passé via la variable d'environnement
``ADMIN_PASSWORD`` pour ne pas le laisser dans l'historique shell :

    ADMIN_PASSWORD='motdepasse-fort' python scripts/create_admin.py --username admin

Si le compte existe déjà, il est promu admin + actif (pas de reset du
mot de passe — utiliser /auth/password ou réinstaller).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import auth  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Créer/promouvoir un admin")
    p.add_argument("--username", required=True)
    p.add_argument("--password", default=os.getenv("ADMIN_PASSWORD", ""))
    args = p.parse_args()

    if not args.password:
        print("Erreur : fournir --password ou ADMIN_PASSWORD", file=sys.stderr)
        return 2

    import uuid
    from datetime import datetime, timezone
    with auth._db() as conn:
        row = conn.execute("SELECT id FROM users WHERE username=?",
                           (args.username,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, role,"
                " status, created_at) VALUES (?, ?, ?, 'admin', 'active', ?)",
                (str(uuid.uuid4()), args.username,
                 auth.hash_password(args.password),
                 datetime.now(timezone.utc).isoformat()))
            print(f"Admin créé : {args.username}")
        else:
            conn.execute(
                "UPDATE users SET role='admin', status='active',"
                " password_hash=? WHERE id=?",
                (auth.hash_password(args.password), row[0]))
            print(f"Admin promu/reset : {args.username}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
