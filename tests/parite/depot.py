"""Deux copies indépendantes de la révision testée, avec un amont local immobile."""
import subprocess
import sys
from pathlib import Path


def git(dossier, *arguments):
    return subprocess.check_output(["git", "-C", str(dossier), *arguments], text=True).strip()


def preparer(racine, dossier, retour=False):
    # Le battement de PO fait git fetch puis compare HEAD à origin/main. Sur la branche de CI,
    # les deux serveurs émettraient chacun leur propre alerte, avec deux UUID et deux dates.
    # Garder le vrai dépôt et son historique, mais lui donner le même amont pendant tout le banc.
    revision = git(racine, "rev-parse", "HEAD")
    amont = dossier / "amont.git"
    depot = dossier / ("depot-bis" if retour else "depot")
    if not retour:
        amont.mkdir()
        git(amont, "init", "-q", "--bare", "--initial-branch=main")
        # actions/checkout ne fournit que les soixante derniers commits.
        git(amont, "fetch", "-q", "--no-tags", "--update-shallow", str(racine),
            f"{revision}:refs/heads/main")
    if git(amont, "rev-parse", "refs/heads/main") != revision:
        raise RuntimeError("le retour ne porte pas sur la révision initiale")
    git(dossier, "clone", "-q", "--no-local", "--single-branch", "--branch", "main",
        str(amont), str(depot))
    for nom in ("HEAD", "refs/remotes/origin/main"):
        if git(depot, "rev-parse", nom) != revision:
            raise RuntimeError(f"{nom} ne désigne pas la révision testée")
    return depot


if __name__ == "__main__":
    print(preparer(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "retour"))
