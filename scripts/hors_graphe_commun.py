"""Regles et primitives partagees du lot D05 (inventaire hors graphe).

Un seul endroit porte : les quatre dispositions, les raisons nommees, la lecture
du manifeste, la garde de chemin et la chaine de decision. Le verificateur du
temoin (`check_hors_graphe_manifest.py`) et l'exporteur de copie gelee
(`export_hors_graphe_manifest.py`) importent ce module : ils ne peuvent pas
diverger sans que l'un des deux cesse de passer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA_VERSION = 1
REGLES_VERSION = "d05-hors-graphe-v1"

# Les quatre dispositions du contrat. Aucune autre n'est admise.
DISPOSITIONS = ("reprise", "lecture_seule", "reconstitution", "incompatible")

# Chaque raison est un identifiant STABLE, cite mot pour mot par le document.
# Les dix premieres viennent du temoin ; les cinq suivantes naissent de
# l'exporteur de copie gelee (voir la section dediee du document).
RAISONS = (
    "presente-et-conforme",
    "fichier-absent",
    "hash-divergent",
    "instance-absente",
    "empreinte-non-calculable",
    "empreinte-sans-raison",
    "reconstruit-depuis-la-source",
    "absent",
    "secret-hors-manifeste",
    "hors-procedure",
    "orphelin",
    "double-id",
    "procedure-sans-hash",
    "portee-non-attestee",
    "provenance-absente",
    "provenance-divergente",
    "hors-racine",
    "racine-profil-actif",
    "fichier-non-regulier",
)

# Un secret ne se manifeste jamais au-dela du NOM de sa reference.
SECRET_CLASSES = ("cle-identite", "coffre-secrets")

# Ce que l'exporteur refuse d'OUVRIR : jamais un octet lu, seulement constate.
FICHIERS_SECRETS = ("identity.key", "identity.key.tmp", ".key.tmp")


class Refus(Exception):
    """Un refus nomme : le manifeste n'est pas ecrit, la raison est stable."""

    def __init__(self, raison: str, detail: str = ""):
        super().__init__(f"{raison}: {detail}" if detail else raison)
        self.raison = raison
        self.detail = detail


def empreinte_flux(f) -> str:
    h = hashlib.sha256()
    for bloc in iter(lambda: f.read(1 << 20), b""):
        h.update(bloc)
    return h.hexdigest()


def empreinte(chemin: Path) -> str:
    with chemin.open("rb") as f:
        return empreinte_flux(f)


def resoudre_sous(racine: Path, relatif: str | None) -> Path | None:
    """Un chemin qui sort de la racine est refuse, pas lu."""
    if relatif is None:
        return None
    if Path(relatif).is_absolute():
        raise Refus("hors-racine", relatif)
    cible = (racine / relatif).resolve()
    if cible != racine and racine not in cible.parents:
        raise Refus("hors-racine", relatif)
    return cible


def charger_manifeste(chemin: Path) -> dict:
    manifeste = json.loads(chemin.read_text(encoding="utf-8"))
    if manifeste.get("schema_version") != SCHEMA_VERSION:
        raise SystemExit(f"schema_version inattendu: {manifeste.get('schema_version')}")
    if manifeste.get("regles_version") != REGLES_VERSION:
        raise SystemExit(f"regles_version inattendu: {manifeste.get('regles_version')}")
    return manifeste


def constat(cible: Path | None) -> dict:
    if cible is None or not cible.exists():
        return {"present": False, "hash": None, "taille": None}
    if cible.is_dir():
        return {"present": True, "hash": None, "taille": 0}
    return {"present": True, "hash": empreinte(cible), "taille": cible.stat().st_size}


def refus_avant_constat(classe: str, regle: dict) -> tuple[str, str] | None:
    """R1 et R2 ne necessitent aucun acces au chemin de l'artefact."""
    # R1 — un secret ne se copie ni ne s'empreint, quoi qu'il arrive ensuite.
    if classe in SECRET_CLASSES:
        return "incompatible", "secret-hors-manifeste"
    # R2 — une classe que PO ne possede pas ne s'ouvre que par la procedure de son proprietaire.
    if regle["disposition_nominale"] == "incompatible":
        return "incompatible", "hors-procedure"
    return None


def decider_apres_constat(
    artefact: dict, regle: dict, instances: list[str], constat_: dict,
) -> tuple[str, str]:
    """R3 a R8, une fois les refus sans lecture ecartes."""
    h = (artefact.get("hash") or {}).get("valeur")
    # R3 — un derive se reconstruit ; ses octets ne l'attestent jamais.
    if regle["derivable"]:
        return "reconstitution", "reconstruit-depuis-la-source"
    # R4 — sans empreinte, aucune reprise : une raison doit etre nommee.
    if h is None:
        if not (artefact.get("hash") or {}).get("raison"):
            return "incompatible", "empreinte-sans-raison"
        return "lecture_seule", "empreinte-non-calculable"
    # R5 — absent : refuse si la classe exige sa presence, lisible seule sinon.
    if not constat_["present"]:
        if regle["exigence"] == "requise":
            return "incompatible", "fichier-absent"
        return "lecture_seule", "absent"
    # R6 — les octets ne sont pas ceux enregistres : jamais une reprise.
    if constat_["hash"] != h or constat_["taille"] != artefact["taille"]:
        return "incompatible", "hash-divergent"
    # R7 — une transcription ne reprend que si son instance est encore declaree.
    if artefact["classe"] == "transcription-native" and artefact.get("instance") not in instances:
        return "lecture_seule", "instance-absente"
    return regle["disposition_nominale"], "presente-et-conforme"


def decider(artefact: dict, catalogue: dict, instances: list[str], constat_: dict) -> tuple[str, str]:
    """La chaine complete pour les appelants disposant deja d'un constat admissible."""
    classe = artefact["classe"]
    regle = catalogue[classe]
    return refus_avant_constat(classe, regle) or decider_apres_constat(artefact, regle, instances, constat_)
