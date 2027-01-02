#!/usr/bin/env python3
"""Exporteur D05 — qualification sur copie synthetique, en lecture seule.

Entree : une copie synthetique et un fichier de references exportees (sessions,
documents, pieces jointes). Un SHA-256 attendu controle l'integrite du temoin. Aucune
base n'est ouverte, aucune cle lue, aucun coffre, aucun WAL.

Sortie : un nouveau manifeste synthetique dans un dossier existant hors de la
copie. La qualification reelle exige une attestation D01/D02 independante.

Usage
    Voir docs/migration/HORS-GRAPHE-INVENTAIRE.md.

Codes : 0 manifeste ecrit ; 3 refus nomme (aucun fichier ecrit) ; 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import UUID, uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hors_graphe_commun import (  # noqa: E402
    FICHIERS_SECRETS,
    REGLES_VERSION,
    SCHEMA_VERSION,
    Refus,
    charger_manifeste,
    decider,
    empreinte_flux,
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
    return enfant == parent or parent in enfant.parents


def valider_provenance(args: argparse.Namespace) -> tuple[Path, Path]:
    """Valide le temoin et le parent physique de la nouvelle sortie."""
    if not args.temoin_synthetique:
        raise Refus("attestation-reelle-indisponible", "une attestation D01/D02 independante est requise")
    if os.name != "posix":
        raise Refus("hors-procedure", "lecture par descripteur indisponible")
    if not args.source.strip() or not args.format.strip():
        raise Refus("provenance-absente", "source ou format non fourni")
    if not re.fullmatch(r"po@[0-9a-f]{7,40}", args.source) or args.format != "export-refs/v1":
        raise Refus("provenance-divergente", "identifiant de source ou format de references invalide")
    if not args.racine_id or not args.references_sha256:
        raise Refus("provenance-absente", "identite de racine ou empreinte des references absente")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.racine_id):
        raise Refus("provenance-divergente", "identite de racine invalide")
    if not re.fullmatch(r"[0-9a-f]{64}", args.references_sha256):
        raise Refus("provenance-divergente", "empreinte des references invalide")
    try:
        racine = Path(args.racine).expanduser().resolve(strict=True)
        profil = racine_profil_actif().resolve()
    except (OSError, RuntimeError) as e:
        raise Refus("provenance-absente", "racine de copie inaccessible") from e
    if not racine.is_dir():
        raise Refus("provenance-absente", "racine de copie absente")
    if dedans(racine, profil) or dedans(profil, racine):
        raise Refus("racine-profil-actif", "la racine chevauche le profil PO vivant")
    sortie = Path(args.sortie).expanduser()
    if not sortie.name or sortie.name == "..":
        raise Refus("sortie-indisponible", "nom de manifeste invalide")
    try:
        parent = sortie.parent.resolve(strict=True)
    except (OSError, RuntimeError) as e:
        raise Refus("sortie-indisponible", "le dossier de sortie doit exister") from e
    if dedans(parent, racine):
        raise Refus("hors-racine", "la sortie ne peut pas vivre dans la source")
    if dedans(parent, profil):
        raise Refus("racine-profil-actif", "la sortie ne peut pas vivre dans le profil vivant")
    return racine, parent / sortie.name


@contextmanager
def fichier_regulier(racine_fd: int, relatif: Path, *, lire: bool = True):
    """Ne suit aucun lien. Vérifie le type avant d'ouvrir et l'identité avant de lire."""
    if relatif.is_absolute() or not relatif.parts or ".." in relatif.parts:
        raise Refus("hors-racine", "chemin d'artefact invalide")
    drapeaux = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as ressources:
        parent = racine_fd
        try:
            for composant in relatif.parts[:-1]:
                parent = os.open(composant, drapeaux | os.O_DIRECTORY, dir_fd=parent)
                ressources.callback(os.close, parent)
            infos = os.stat(relatif.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            yield None, None
            return
        except OSError as e:
            raise Refus("fichier-non-regulier", "chemin d'artefact inaccessible ou non regulier") from e
        if not stat.S_ISREG(infos.st_mode) or infos.st_nlink != 1:
            raise Refus("fichier-non-regulier", "l'artefact doit etre un fichier regulier sans lien")
        if not lire:
            yield infos, None
            return
        try:
            fd = os.open(relatif.name, drapeaux | os.O_NONBLOCK, dir_fd=parent)
        except OSError as e:
            raise Refus("fichier-non-regulier", "l'artefact a change avant ouverture") from e
        with os.fdopen(fd, "rb") as fichier:
            ouvert = os.fstat(fichier.fileno())
            if not stat.S_ISREG(ouvert.st_mode) or ouvert.st_nlink != 1 or not os.path.samestat(infos, ouvert):
                raise Refus("fichier-non-regulier", "l'identite de l'artefact a change avant lecture")
            yield ouvert, fichier
            apres = os.fstat(fichier.fileno())
            if (apres.st_size, apres.st_mtime_ns, apres.st_ctime_ns) != (
                ouvert.st_size, ouvert.st_mtime_ns, ouvert.st_ctime_ns
            ):
                raise Refus("provenance-divergente", "l'artefact a change pendant la lecture")


def charger_references(racine: Path, racine_fd: int, args: argparse.Namespace) -> dict:
    chemin = Path(args.references).expanduser()
    if chemin.name != "references.json" or chemin.parent.resolve() != racine:
        raise Refus("hors-racine", "les references doivent etre le fichier references.json de la copie")
    with fichier_regulier(racine_fd, Path(chemin.name)) as (_, fichier):
        if fichier is None:
            raise Refus("provenance-absente", "references exportees absentes")
        octets = fichier.read()
    if hashlib.sha256(octets).hexdigest() != args.references_sha256:
        raise Refus("provenance-divergente", "empreinte des references divergente")
    try:
        refs = json.loads(octets)
    except (ValueError, UnicodeError) as e:
        raise Refus("provenance-divergente", "references illisibles") from e
    attendus = {"schema_version": SCHEMA_VERSION, "source": args.source.strip(),
                "format_version": args.format.strip(), "racine_id": args.racine_id}
    if not isinstance(refs, dict) or any(refs.get(k) != v for k, v in attendus.items()):
        raise Refus("provenance-divergente", "source, format ou identite de racine divergente")
    for cle, type_entree in (("instances_attestees", str), ("sessions", dict),
                             ("documents", dict), ("pieces_jointes", dict)):
        entrees = refs.get(cle, [])
        if not isinstance(entrees, list) or any(not isinstance(e, type_entree) for e in entrees):
            raise Refus("provenance-divergente", f"liste {cle} invalide")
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


def identifiant_uuid(valeur: str | None) -> str:
    try:
        return str(UUID(valeur)) if valeur else ""
    except (AttributeError, TypeError, ValueError) as e:
        raise Refus("portee-non-attestee", "identifiant UUID invalide") from e


def preuve_attendue(reference: dict) -> tuple[str | None, int | None]:
    sha, taille = reference.get("sha256"), reference.get("taille")
    if sha is not None and (not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha)):
        raise Refus("provenance-divergente", "empreinte d'artefact invalide")
    if taille is not None and (type(taille) is not int or taille < 0):
        raise Refus("provenance-divergente", "taille d'artefact invalide")
    return sha.lower() if sha else None, taille


def constater(racine_fd: int, relatif: str, *, lire: bool) -> dict:
    with fichier_regulier(racine_fd, Path(relatif), lire=lire) as (infos, fichier):
        return {"present": infos is not None,
                "hash": empreinte_flux(fichier) if fichier is not None else None,
                "taille": infos.st_size if fichier is not None else None}


def exporter_sessions(refs: dict, racine_fd: int, catalogue: dict) -> list[dict]:
    instances = refs.get("instances_attestees") or []
    sorties = []
    for session in refs.get("sessions", []):
        ident, instance = session.get("transcript_id"), session.get("instance")
        session_id = identifiant_uuid(session.get("session"))
        projet = identifiant_uuid(session.get("projet"))
        if not ident or not session_id or not instance:
            raise Refus("portee-non-attestee", "session incomplete")
        if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v)
               for v in (instance, ident)):
            raise Refus("hors-racine", "instance ou transcript hors du modele de chemin")
        relatif = f"native-transcripts/{instance}/{ident}.json"
        sha, taille = preuve_attendue(session)
        c = constater(racine_fd, relatif, lire=bool(projet and instance in instances and sha and taille is not None))
        if not c["present"]:
            disposition, raison = "incompatible", "fichier-absent"
        elif instance not in instances:
            disposition, raison = "lecture_seule", "instance-absente"
        elif not projet:
            disposition, raison = "lecture_seule", "portee-non-attestee"
        else:
            artefact = {"classe": "transcription-native", "instance": instance, "taille": taille,
                        "hash": {"valeur": sha if taille is not None else None,
                                 "raison": "preuve-externe-absente"}}
            disposition, raison = decider(artefact, catalogue, instances, c)
        sorties.append(entree("transcription-native", ident,
                              {"type": "session", "id": session_id, "projet": projet or None}, relatif,
                              c["taille"], c["hash"], disposition, raison))
    return sorties


def exporter_documents(refs: dict, racine_fd: int, catalogue: dict) -> list[dict]:
    sorties = []
    for document in refs.get("documents", []):
        ident = identifiant_uuid(document.get("document"))
        sha, taille = preuve_attendue(document)
        if not ident:
            raise Refus("portee-non-attestee", "document sans identifiant")
        if not sha:
            # Sans empreinte, rien n'est attestable : on refuse la procedure entiere.
            raise Refus("procedure-sans-hash", f"document {ident} sans sha256")
        projet = identifiant_uuid(document.get("projet"))
        relatif = f"documents/{sha[0:2]}/{sha[2:4]}/{sha}"
        c = constater(racine_fd, relatif, lire=bool(projet and taille is not None))
        if not c["present"]:
            disposition, raison = "incompatible", "fichier-absent"
        elif not projet:
            disposition, raison = "lecture_seule", "portee-non-attestee"
        else:
            artefact = {"classe": "document-blob", "taille": taille,
                        "hash": {"valeur": sha if taille is not None else None,
                                 "raison": "taille-externe-absente"}}
            disposition, raison = decider(artefact, catalogue, [], c)
        sorties.append(entree("document-blob", ident,
                              {"type": "document", "id": ident, "projet": projet or None}, relatif,
                              c["taille"], c["hash"], disposition, raison))
    return sorties


def exporter_pieces(refs: dict, documents: dict[str, dict], sessions: dict[str, dict]) -> list[dict]:
    sorties = []
    for piece in refs.get("pieces_jointes", []):
        ident = identifiant_uuid(piece.get("piece"))
        session_id = identifiant_uuid(piece.get("session"))
        document_id = identifiant_uuid(piece.get("document"))
        if not ident or not session_id:
            raise Refus("portee-non-attestee", "piece jointe incomplete")
        document, session = documents.get(document_id), sessions.get(session_id)
        projet = session["portee"]["projet"] if session else None
        relatif = taille = sha = None
        if not projet or not document or document["portee"]["projet"] != projet:
            disposition, raison = "incompatible", "portee-non-attestee"
        elif document["disposition"] != "reprise":
            disposition, raison = document["disposition"], document["raison"]
            relatif = document["chemin_relatif"]
        else:
            relatif, taille, sha = (document[k] for k in ("chemin_relatif", "taille", "sha256"))
            sha_piece, taille_piece = preuve_attendue(piece)
            if (sha_piece is not None and sha_piece != sha) or (taille_piece is not None and taille_piece != taille):
                disposition, raison = "incompatible", "hash-divergent"
            else:
                disposition, raison = document["disposition"], document["raison"]
        sorties.append(entree("piece-jointe-message", ident,
                              {"type": "session", "id": session_id, "projet": projet,
                               "document": document_id or None}, relatif,
                              taille, sha, disposition, raison))
    return sorties


def orphelins(racine_fd: int, nommes: set[str]) -> list[dict]:
    trouves = []
    drapeaux = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def parcourir(parent: int, chemin: Path, dossiers: tuple[str, ...], fichier: str) -> None:
        with os.scandir(parent) as elements:
            for e in elements:
                relatif = chemin / e.name
                if not dossiers:
                    nom = relatif.as_posix()
                    if (nom not in nommes and re.fullmatch(fichier, e.name)
                            and e.is_file(follow_symlinks=False)):
                        trouves.append(entree("fichier-non-reference", nom, {"type": "fichier", "id": nom},
                                              nom, None, None, "lecture_seule", "orphelin"))
                elif re.fullmatch(dossiers[0], e.name) and e.is_dir(follow_symlinks=False):
                    enfant = os.open(e.name, drapeaux, dir_fd=parent)
                    try:
                        parcourir(enfant, relatif, dossiers[1:], fichier)
                    finally:
                        os.close(enfant)

    try:
        # Seuls les noms des fichiers de clé à la racine sont recensés.
        with os.scandir(racine_fd) as elements:
            for e in elements:
                if e.name in FICHIERS_SECRETS:
                    trouves.append(entree("cle-identite", e.name, {"type": "fichier", "id": e.name},
                                          e.name, None, None, "incompatible", "secret-hors-manifeste"))
        parcourir(racine_fd, Path(), ("native-transcripts", r"[A-Za-z0-9_-]{1,64}"),
                  r"[A-Za-z0-9_-]{1,64}\.json")
        parcourir(racine_fd, Path(), ("documents", r"[a-f0-9]{2}", r"[a-f0-9]{2}"), r"[a-f0-9]{64}")
    except OSError as e:
        raise Refus("fichier-non-regulier", "arborescence d'inventaire illisible ou modifiee") from e
    return trouves


def controler_doublons(entrees: list[dict]) -> None:
    vus = set()
    for e in entrees:
        cle = (e["classe"], e["id"])
        if cle in vus:
            raise Refus("double-id", f"{e['classe']}/{e['id']}")
        vus.add(cle)


def construire(args: argparse.Namespace, racine: Path) -> dict:
    catalogue = charger_manifeste(MANIFESTE_CATALOGUE)["catalogue"]
    with ExitStack() as ressources:
        try:
            racine_fd = os.open(racine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as e:
            raise Refus("provenance-absente", "racine de copie gelee inaccessible") from e
        ressources.callback(os.close, racine_fd)
        refs = charger_references(racine, racine_fd, args)
        sessions = exporter_sessions(refs, racine_fd, catalogue)
        documents = exporter_documents(refs, racine_fd, catalogue)
        entrees = sessions + documents
        controler_doublons(entrees)
        par_session = {e["portee"]["id"]: e for e in sessions}
        if len(par_session) != len(sessions):
            raise Refus("double-id", "plusieurs transcripts pour une meme session")
        entrees += exporter_pieces(refs, {e["id"]: e for e in documents}, par_session)
        nommes = {e["chemin_relatif"] for e in entrees if e["chemin_relatif"]}
        entrees += orphelins(racine_fd, nommes)
        controler_doublons(entrees)

    entrees.sort(key=lambda e: (e["classe"], e["id"]))
    resume = {d: sum(1 for e in entrees if e["disposition"] == d)
              for d in ("reprise", "lecture_seule", "reconstitution", "incompatible")}
    return {
        "schema_version": SCHEMA_VERSION,
        "qualification": "synthetique",
        "regles_version": REGLES_VERSION,
        "source": args.source.strip(),
        "format": args.format.strip(),
        "racine_id": args.racine_id,
        "references_sha256": args.references_sha256,
        "longueur_entrees": len(entrees),
        "resume": resume,
        "entrees": entrees,
    }


def verifier_dossier_sortie(parent_fd: int, parent: Path) -> None:
    if not os.path.samestat(os.fstat(parent_fd), parent.stat(follow_symlinks=False)):
        raise Refus("sortie-indisponible", "le dossier de sortie a change")


def ecrire(manifeste: dict, sortie: Path, parent_fd: int) -> str:
    octets = (json.dumps(manifeste, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    temporaire = f".d05-{uuid4().hex}"
    verifier_dossier_sortie(parent_fd, sortie.parent)
    fd = os.open(temporaire, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=parent_fd)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(octets)
            f.flush()
            os.fsync(f.fileno())
        verifier_dossier_sortie(parent_fd, sortie.parent)
        os.link(temporaire, sortie.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd,
                follow_symlinks=False)
    except FileExistsError as e:
        raise Refus("sortie-deja-presente", "le manifeste doit avoir un nouveau nom") from e
    finally:
        os.unlink(temporaire, dir_fd=parent_fd)
    return hashlib.sha256(octets).hexdigest()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--temoin-synthetique", action="store_true",
                        help="qualifier uniquement un jeu de donnees synthetiques")
    parser.add_argument("--racine", required=True, help="racine de la copie synthetique (lecture seule)")
    parser.add_argument("--references", required=True, help="references exportees (sessions, documents)")
    parser.add_argument("--source", required=True, help="identifiant de source, ex. po@4a2e1b0f")
    parser.add_argument("--format", required=True, help="identifiant de format des references")
    parser.add_argument("--sortie", required=True, help="manifeste a ecrire (hors de la source)")
    parser.add_argument("--racine-id", default=None, help="etiquette de la racine (jamais un chemin absolu)")
    parser.add_argument("--references-sha256", help="empreinte attendue des references du temoin")
    args = parser.parse_args(argv)

    try:
        racine, sortie = valider_provenance(args)
        drapeaux = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as ressources:
            parent_fd = os.open(sortie.parent, drapeaux)
            ressources.callback(os.close, parent_fd)
            verifier_dossier_sortie(parent_fd, sortie.parent)
            manifeste = construire(args, racine)
            digest = ecrire(manifeste, sortie, parent_fd)
    except Refus as refus:
        print(f"REFUS {refus.raison}: {refus.detail}", file=sys.stderr)
        return 3
    except OSError:
        print("REFUS echec-io: la lecture ou la publication du manifeste a echoue", file=sys.stderr)
        return 3
    # Aucun contenu, aucun chemin absolu, aucun octet de fichier : des comptes.
    print("qualification synthetique")
    print("resume " + " ".join(f"{k}={v}" for k, v in manifeste["resume"].items())
          + f" entrees={manifeste['longueur_entrees']}")
    print(f"manifeste ecrit ({digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
