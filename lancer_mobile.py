"""Construit l'appli mobile et la sert sur le réseau local (Wi-Fi de la maison).

Usage :

    python lancer_mobile.py            # construit puis sert sur le port 8000
    python lancer_mobile.py --port 9000

Ensuite, sur le téléphone connecté au même Wi-Fi, ouvrir l'adresse affichée.
Pour l'installer comme une vraie appli (icône, plein écran, hors connexion),
l'appli doit être servie en HTTPS : c'est le rôle de la version en ligne
construite chaque matin par GitHub (voir README, « Appli mobile »).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socket
from pathlib import Path

from config import BASE_DIR
from mobile.exporter import exporter

DOSSIER_SITE = BASE_DIR / "site"


def adresse_locale() -> str:
    """Adresse IP du PC sur le réseau local (sans rien envoyer)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sonde:
        try:
            sonde.connect(("192.168.0.1", 1))
            return sonde.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--sans-calcul",
        action="store_true",
        help="servir le dossier site/ existant sans recalculer les pronos",
    )
    arguments = parser.parse_args()

    if not arguments.sans_calcul or not Path(DOSSIER_SITE).exists():
        etat = exporter(DOSSIER_SITE)
        print(
            f"Pronos prêts : {etat['courses_a_venir']} course(s) à venir, "
            f"{etat['archives']} course(s) terminée(s)."
        )

    gestionnaire = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(DOSSIER_SITE)
    )
    with http.server.ThreadingHTTPServer(("0.0.0.0", arguments.port), gestionnaire) as serveur:
        print(
            "HUUHUU CHEVAL est servi :\n"
            f"  - sur ce PC : http://localhost:{arguments.port}\n"
            f"  - sur le téléphone (même Wi-Fi) : "
            f"http://{adresse_locale()}:{arguments.port}\n"
            "Ctrl+C pour arrêter."
        )
        try:
            serveur.serve_forever()
        except KeyboardInterrupt:
            print("\nLe cheval rentre à l'écurie.")


if __name__ == "__main__":
    main()
