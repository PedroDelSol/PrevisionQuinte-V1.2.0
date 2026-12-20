"""Lanceur compatible avec le bouton F5 de Visual Studio 2022."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    app = Path(__file__).resolve().with_name("app.py")
    commande = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.headless=false",
        "--browser.gatherUsageStats=false",
    ]
    # Streamlit utilise des exceptions internes pour arrêter ou relancer le
    # script. Le sous-processus évite que Visual Studio les traite comme des
    # erreurs applicatives pendant une session de débogage.
    resultat = subprocess.run(commande, check=False)
    raise SystemExit(resultat.returncode)
