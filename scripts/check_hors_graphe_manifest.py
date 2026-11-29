#!/usr/bin/env python3
"""Verificateur du manifeste hors graphe (lot D05).

Ce script applique, sur un temoin SYNTHETIQUE, les regles de disposition ecrites
dans `docs/migration/HORS-GRAPHE-INVENTAIRE.md`, et refuse tout ce qui n'est pas
prouve. Il ne lit que l'arbre de fixtures qu'il declare : tout chemin hors de
`tests/fixtures/hors_graphe` est refuse avant lecture (aucune donnee reelle).

Usage :
    python3 scripts/check_hors_graphe_manifest.py
    python3 scripts/check_hors_graphe_manifest.py --json

Sortie : une ligne `disposition raison classe/id` par artefact, triee, puis un
resume. Code 0 si tout concorde, 1 sinon.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hors_graphe_commun as commun  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "hors_graphe"
DOC = REPO / "docs" / "migration" / "HORS-GRAPHE-INVENTAIRE.md"

CHAMPS_OBLIGATOIRES = ("classe", "id", "source", "portee", "chemin", "hash", "taille", "attendu")


def resoudre(racine: Path, relatif: str | None) -> Path | None:
    try:
        return commun.resoudre_sous(racine, relatif)
    except commun.Refus as refus:
        raise SystemExit(f"chemin hors racine temoin refuse: {refus.detail}") from refus


def charger() -> tuple[dict, dict, Path]:
    manifeste = commun.charger_manifeste(FIXTURE / "manifeste.v1.json")
    racine = (REPO / manifeste["racine_temoin"]).resolve()
    if not racine.is_dir() or FIXTURE.resolve() not in racine.parents:
        raise SystemExit(f"racine temoin hors du perimetre autorise: {racine}")
    return manifeste, json.loads((FIXTURE / "cas.json").read_text(encoding="utf-8")), racine


def verifier(manifeste: dict, racine: Path) -> list[dict]:
    catalogue = manifeste["catalogue"]
    instances = manifeste.get("instances_declarees", [])
    verdicts = []
    vus = set()
    for artefact in manifeste["artefacts"]:
        absents = [c for c in CHAMPS_OBLIGATOIRES if c not in artefact]
        if absents:
            raise SystemExit(f"{artefact.get('classe')}/{artefact.get('id')}: champs manquants {absents}")
        if artefact["classe"] not in catalogue:
            raise SystemExit(f"classe inconnue: {artefact['classe']}")
        cle = f"{artefact['classe']}/{artefact['id']}"
        if cle in vus:
            raise SystemExit(f"cle dupliquee dans le manifeste: {cle}")
        vus.add(cle)
        regle = catalogue[artefact["classe"]]
        refus = commun.refus_avant_constat(artefact["classe"], regle)
        if refus is None:
            c = commun.constat(resoudre(racine, artefact["chemin"]))
            disposition, raison = commun.decider_apres_constat(artefact, regle, instances, c)
            present = c["present"]
        else:
            disposition, raison = refus
            present = None
        verdicts.append(
            {
                "cle": cle,
                "chemin": artefact["chemin"],
                "present": present,
                "disposition": disposition,
                "raison": raison,
                "attendu": artefact["attendu"],
            }
        )
    return verdicts


def orphelins(manifeste: dict, racine: Path) -> list[dict]:
    nommes = set()
    exclus = set()
    for artefact in manifeste["artefacts"]:
        chemin = artefact["chemin"]
        if not chemin:
            continue
        classe = artefact["classe"]
        if commun.refus_avant_constat(classe, manifeste["catalogue"][classe]) is None:
            nommes.add(resoudre(racine, chemin))
        else:
            exclus.add(Path(chemin).as_posix())
    trouves = []
    for fichier in sorted(racine.rglob("*")):
        relatif = fichier.relative_to(racine).as_posix()
        if relatif in exclus or not fichier.is_file() or fichier.resolve() in nommes:
            continue
        trouves.append(
            {
                "cle": f"orphelin/{relatif}",
                "chemin": relatif,
                "present": True,
                "disposition": "lecture_seule",
                "raison": "orphelin",
                "attendu": None,
            }
        )
    return trouves


def controler_cas(cas: dict, verdicts: list[dict], trouves: list[dict]) -> list[str]:
    """Chaque artefact est couvert par au moins un cas ; aucun cas ne nomme un inconnu."""
    erreurs = []
    couverts: set[str] = set()
    connus = {v["cle"] for v in verdicts}
    for c in cas["cas"]:
        for cle in c["artefacts"]:
            if cle not in connus:
                erreurs.append(f"cas {c['nom']} nomme un artefact inconnu: {cle}")
            # Un temoin peut servir deux scenarios (le redemarrage relit le meme
            # fichier perdu) : l'exigence est la couverture, pas la partition.
            couverts.add(cle)
        for relatif in c.get("fichiers_orphelins", []):
            if not any(o["chemin"] == relatif for o in trouves):
                erreurs.append(f"cas {c['nom']} attend un orphelin absent: {relatif}")
    # Un fichier que personne ne declare est un ecart du temoin, pas un silence.
    declares = {rel for c in cas["cas"] for rel in c.get("fichiers_orphelins", [])}
    for relatif in sorted({o["chemin"] for o in trouves} - declares):
        erreurs.append(f"orphelin non declare par un cas: {relatif}")
    for cle in sorted(connus - couverts):
        erreurs.append(f"artefact non couvert par un cas: {cle}")
    return erreurs


def controler_document() -> list[str]:
    """Le document cite chaque disposition et chaque raison : sinon, les deux derives."""
    if not DOC.is_file():
        return [f"document absent: {DOC}"]
    texte = DOC.read_text(encoding="utf-8")
    erreurs = [f"raison non citee par le document: {r}" for r in commun.RAISONS if r not in texte]
    erreurs += [f"disposition non citee par le document: {d}" for d in commun.DISPOSITIONS if d not in texte]
    return erreurs


def controler_reprises(verdicts: list[dict]) -> list[str]:
    """Post-condition : une reprise exige presence, empreinte, concordance, classe nominale."""
    erreurs = []
    for v in verdicts:
        if v["disposition"] != "reprise":
            continue
        if not v["present"]:
            erreurs.append(f"reprise d'un fichier absent: {v['cle']}")
        if v["raison"] != "presente-et-conforme":
            erreurs.append(f"reprise avec la raison {v['raison']}: {v['cle']}")
    return erreurs


def emprendre(verdicts: list[dict], trouves: list[dict]) -> str:
    canonique = [
        f"{v['cle']}|{v['disposition']}|{v['raison']}|{v['present']}" for v in verdicts + trouves
    ]
    return hashlib.sha256("\n".join(sorted(canonique)).encode()).hexdigest()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="sortie JSON au lieu du texte")
    args = parser.parse_args(argv)

    manifeste, cas, racine = charger()

    # Deux passes : la seconde est le redemarrage. Meme verdict, sinon effet double.
    verdicts = verifier(manifeste, racine)
    trouves = orphelins(manifeste, racine)
    premiere = emprendre(verdicts, trouves)
    seconde = emprendre(verifier(manifeste, racine), orphelins(manifeste, racine))

    erreurs = []
    if premiere != seconde:
        erreurs.append("deux passes de verification divergent: effet double")
    for v in verdicts:
        if v["attendu"] is None:
            continue
        if v["disposition"] != v["attendu"]["disposition"] or v["raison"] != v["attendu"]["raison"]:
            erreurs.append(
                f"{v['cle']}: attendu {v['attendu']['disposition']}/{v['attendu']['raison']}, "
                f"obtenu {v['disposition']}/{v['raison']}"
            )
    erreurs += controler_cas(cas, verdicts, trouves)
    erreurs += controler_reprises(verdicts)
    erreurs += controler_document()

    tous = verdicts + trouves
    resume = {d: sum(1 for v in tous if v["disposition"] == d) for d in commun.DISPOSITIONS}

    if args.json:
        print(json.dumps(
            {
                "source": manifeste["source"],
                "regles_version": manifeste["regles_version"],
                "digest": premiere,
                "resume": resume,
                "verdicts": sorted(tous, key=lambda v: v["cle"]),
                "erreurs": erreurs,
            },
            ensure_ascii=False,
            indent=2,
        ))
    else:
        for v in sorted(tous, key=lambda v: v["cle"]):
            print(f"{v['disposition']:<14} {v['raison']:<26} {v['cle']}")
        print()
        print(f"source {manifeste['source']} — regles {manifeste['regles_version']}")
        print("resume " + " ".join(f"{k}={v}" for k, v in resume.items()))
        print(f"digest {premiere} (identique apres seconde passe)")
        for e in erreurs:
            print(f"ECHEC {e}")
        print("OK" if not erreurs else f"{len(erreurs)} echec(s)")
    return 0 if not erreurs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
