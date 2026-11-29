#!/usr/bin/env python3
"""Exporteur D05 — manifeste d'une copie gelee, en LECTURE SEULE.

Entree unique : une racine de copie gelee explicitement fournie et attestee, plus
un fichier de references exportees (sessions, documents, pieces jointes). Aucune
base n'est ouverte, aucune cle lue, aucun coffre, aucun WAL.

Sortie : un manifeste de chemins RELATIFS avec longueur et sha256, ecrit AILLEURS
que dans la copie. Le processus ne renvoie jamais d'octets ni de contenu : ni
dans le manifeste, ni sur la sortie standard.

Usage :
    python3 scripts/export_hors_graphe_manifest.py \\
        --racine <copie-gelee> --references <references.json> \\
        --source 'po@4a2e1b0f' --format 'export-refs/v1' \\
        --sortie <manifeste.json> [--racine-id copie-gel-e]

Codes : 0 manifeste ecrit ; 3 refus nomme (aucun fichier ecrit) ; 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hors_graphe_commun import (  # noqa: E402
    FICHIERS_SECRETS,
    REGLES_VERSION,
    SCHEMA_VERSION,
    Refus,
    charger_manifeste,
    constat,
    decider,
    empreinte,
    resoudre_sous,
)

REPO = Path(__file__).resolve().parent.parent
MANIFESTE_CATALOGUE = REPO / "tests" / "fixtures" / "hors_graphe" / "manifeste.v1.json"


def racine_profil_actif(home: Path | None = None) -> Path:
    """Le repertoire du profil PO VIVANT : la copie gelee ne doit jamais etre lui."""
    home = home or Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "project-orchestrator"
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(local) / "ProjectOrchestrator"
    return home / ".config" / "project-orchestrator"


def dedans(enfant: Path, parent: Path) -> bool:
    enfant, parent = enfant.resolve(), parent.resolve()
    return enfant == parent or parent in enfant.parents


def valider_provenance(args: argparse.Namespace) -> tuple[Path, Path]:
    """Refuse une provenance absente, une racine vivante ou une sortie dans la source."""
    if not args.source.strip() or not args.format.strip():
        raise Refus("provenance-absente", "source ou format non fourni")
    racine = Path(args.racine).expanduser()
    if not racine.is_dir():
        raise Refus("provenance-absente", f"racine de copie gelee absente: {racine}")
    profil = racine_profil_actif(Path(args.home) if args.home else None)
    if dedans(racine, profil) or dedans(profil, racine):
        raise Refus("racine-profil-actif", "la racine chevauche le profil PO vivant")
    sortie = Path(args.sortie).expanduser()
    if dedans(sortie, racine):
        raise Refus("hors-racine", "la sortie ne peut pas vivre dans la source")
    if dedans(sortie, profil):
        raise Refus("racine-profil-actif", "la sortie ne peut pas vivre dans le profil vivant")
    return racine.resolve(), sortie


def charger_references(chemin: Path, source: str, format_: str) -> dict:
    if not chemin.is_file():
        raise Refus("provenance-absente", f"references exportees absentes: {chemin}")
    refs = json.loads(chemin.read_text(encoding="utf-8"))
    if refs.get("schema_version") != SCHEMA_VERSION:
        raise Refus("provenance-divergente", "schema_version des references")
    if refs.get("source") != source:
        raise Refus("provenance-divergente", f"source des references: {refs.get('source')}")
    if refs.get("format_version") != format_:
        raise Refus("provenance-divergente", f"format des references: {refs.get('format_version')}")
    return refs


def entree(classe: str, id_: str, portee: dict, chemin_relatif: str | None,
           taille: int | None, sha: str | None, disposition: str, raison: str) -> dict:
    return {
        "classe": classe,
        "id": id_,
        "portee": portee,
        "chemin_relatif": chemin_relatif,
        "taille": taille,
        "sha256": sha,
        "disposition": disposition,
        "raison": raison,
    }


def exporter_sessions(refs: dict, racine: Path, catalogue: dict) -> list[dict]:
    instances = refs.get("instances_attestees") or []
    sorties = []
    for session in refs.get("sessions", []):
        ident = session.get("transcript_id")
        if not ident or not session.get("session") or not session.get("instance"):
            raise Refus("portee-non-attestee", f"session incomplete: {ident or '?'}")
        relatif = f"native-transcripts/{session['instance']}/{ident}.json"
        cible = resoudre_sous(racine, relatif)
        c = constat(cible)
        if not c["present"]:
            # La classe est "requise" : un transcript absent n'est pas une lecture seule,
            # c'est une reprise impossible, nommee (R5 du contrat).
            sorties.append(entree("transcription-native", ident,
                                  {"type": "session", "id": session["session"]}, relatif,
                                  None, None, "incompatible", "fichier-absent"))
            continue
        artefact = {"classe": "transcription-native", "id": ident, "instance": session["instance"],
                    "hash": {"algo": "sha256", "valeur": c["hash"]}}
        disposition, raison = decider(artefact, catalogue, instances, c)
        sorties.append(entree("transcription-native", ident,
                              {"type": "session", "id": session["session"]}, relatif,
                              c["taille"], c["hash"], disposition, raison))
    return sorties


def exporter_documents(refs: dict, racine: Path, catalogue: dict) -> list[dict]:
    sorties = []
    for document in refs.get("documents", []):
        ident = document.get("document")
        sha = (document.get("sha256") or "").strip().lower()
        if not ident:
            raise Refus("portee-non-attestee", "document sans identifiant")
        if not sha:
            # Sans empreinte, rien n'est attestable : on refuse la procedure entiere.
            raise Refus("procedure-sans-hash", f"document {ident} sans sha256")
        relatif = f"documents/{sha[0:2]}/{sha[2:4]}/{sha}"
        cible = resoudre_sous(racine, relatif)
        c = constat(cible)
        artefact = {"classe": "document-blob", "id": ident,
                    "hash": {"algo": "sha256", "valeur": sha}}
        disposition, raison = decider(artefact, catalogue, refs.get("instances_attestees") or [], c)
        sorties.append(entree("document-blob", ident,
                              {"type": "document", "id": ident}, relatif,
                              c["taille"] if c["present"] else None,
                              c["hash"] if c["present"] else None, disposition, raison))
    return sorties


def exporter_pieces(refs: dict, racine: Path, connus: set[str]) -> list[dict]:
    sorties = []
    for piece in refs.get("pieces_jointes", []):
        ident = piece.get("piece")
        sha = (piece.get("sha256") or "").strip().lower()
        if not ident or not piece.get("session"):
            raise Refus("portee-non-attestee", f"piece jointe incomplete: {ident or '?'}")
        if not sha:
            raise Refus("procedure-sans-hash", f"piece jointe {ident} sans sha256")
        relatif = f"documents/{sha[0:2]}/{sha[2:4]}/{sha}"
        cible = resoudre_sous(racine, relatif)
        c = constat(cible)
        # Une piece jointe ne fait que REFERENCER un blob : jamais une seconde copie.
        if not c["present"]:
            disposition, raison = "incompatible", "fichier-absent"
        elif sha not in connus:
            disposition, raison = "incompatible", "fichier-absent"
        else:
            disposition, raison = "reprise", "presente-et-conforme"
        sorties.append(entree("piece-jointe-message", ident,
                              {"type": "session", "id": piece["session"]}, relatif,
                              c["taille"] if c["present"] else None,
                              c["hash"] if c["present"] else None, disposition, raison))
    return sorties


def orphelins(racine: Path, nommes: set[str], references: Path) -> list[dict]:
    trouves = []
    refs_resolues = references.resolve()
    for fichier in sorted(racine.rglob("*")):
        if not fichier.is_file():
            continue
        if fichier.resolve() == refs_resolues or str(fichier.resolve()) in nommes:
            continue
        relatif = fichier.relative_to(racine).as_posix()
        if fichier.name in FICHIERS_SECRETS:
            # Jamais ouvert : ni longueur, ni empreinte.
            trouves.append(entree("cle-identite", relatif, {"type": "fichier", "id": relatif},
                                  relatif, None, None, "incompatible", "secret-hors-manifeste"))
            continue
        trouves.append(entree("fichier-non-reference", relatif, {"type": "fichier", "id": relatif},
                              relatif, fichier.stat().st_size, empreinte(fichier),
                              "lecture_seule", "orphelin"))
    return trouves


def controler_doublons(entrees: list[dict]) -> None:
    vus = set()
    for e in entrees:
        cle = (e["classe"], e["id"])
        if cle in vus:
            raise Refus("double-id", f"{e['classe']}/{e['id']}")
        vus.add(cle)


def construire(args: argparse.Namespace) -> dict:
    racine, _ = valider_provenance(args)
    references = Path(args.references).expanduser()
    refs = charger_references(references, args.source.strip(), args.format.strip())
    catalogue = charger_manifeste(MANIFESTE_CATALOGUE)["catalogue"]

    entrees = exporter_sessions(refs, racine, catalogue)
    entrees += exporter_documents(refs, racine, catalogue)
    connus = {e["sha256"] for e in entrees if e["classe"] == "document-blob" and e["sha256"]}
    entrees += exporter_pieces(refs, racine, connus)
    controler_doublons(entrees)

    nommes = {str(resoudre_sous(racine, e["chemin_relatif"]).resolve()) for e in entrees}
    entrees += orphelins(racine, nommes, references)
    controler_doublons(entrees)

    entrees.sort(key=lambda e: (e["classe"], e["id"]))
    resume = {d: sum(1 for e in entrees if e["disposition"] == d)
              for d in ("reprise", "lecture_seule", "reconstitution", "incompatible")}
    return {
        "schema_version": SCHEMA_VERSION,
        "regles_version": REGLES_VERSION,
        "source": args.source.strip(),
        "format": args.format.strip(),
        "racine_id": args.racine_id or args.source.strip(),
        "longueur_entrees": len(entrees),
        "resume": resume,
        "entrees": entrees,
    }


def ecrire(manifeste: dict, sortie: Path) -> str:
    sortie.parent.mkdir(parents=True, exist_ok=True)
    octets = (json.dumps(manifeste, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    tmp = sortie.with_suffix(sortie.suffix + ".tmp")
    tmp.write_bytes(octets)
    tmp.replace(sortie)
    return hashlib.sha256(octets).hexdigest()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--racine", required=True, help="racine de la copie gelee (lecture seule)")
    parser.add_argument("--references", required=True, help="references exportees (sessions, documents)")
    parser.add_argument("--source", required=True, help="identifiant de source, ex. po@4a2e1b0f")
    parser.add_argument("--format", required=True, help="identifiant de format des references")
    parser.add_argument("--sortie", required=True, help="manifeste a ecrire (hors de la source)")
    parser.add_argument("--racine-id", default=None, help="etiquette de la racine (jamais un chemin absolu)")
    parser.add_argument("--home", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        manifeste = construire(args)
    except Refus as refus:
        print(f"REFUS {refus.raison}: {refus.detail}", file=sys.stderr)
        return 3
    digest = ecrire(manifeste, Path(args.sortie).expanduser())
    # Aucun contenu, aucun chemin absolu, aucun octet de fichier : des comptes.
    print(f"source {manifeste['source']} format {manifeste['format']} "
          f"regles {manifeste['regles_version']}")
    print("resume " + " ".join(f"{k}={v}" for k, v in manifeste["resume"].items())
          + f" entrees={manifeste['longueur_entrees']}")
    print(f"manifeste ecrit ({digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
