#!/usr/bin/env python3
"""Verificateur de l'exporteur D05 (copie gelee, lecture seule).

Rejoue l'exporteur STRICTEMENT sur les fixtures synthetiques de
`tests/fixtures/hors_graphe/export/`, et verifie :

- les cas de refus nommes (source absente, provenance divergente, double id,
  procedure sans hash, chemin hors racine, racine = profil actif, sortie dans la source) ;
- deux sorties OCTET-IDENTIQUES sur le cas nominal ;
- qu'aucun contenu, aucun chemin absolu et aucune valeur secrete ne sortent,
  ni dans le manifeste, ni sur la sortie standard ;
- qu'aucune cle n'est ouverte (l'entree `identity.key` n'a ni longueur ni empreinte).

Aucun build, aucune base, aucune donnee reelle : les seules racines lues sont
celles de `tests/fixtures/hors_graphe/export/` et un profil factice sous /tmp.

Usage : python3 scripts/check_export_hors_graphe.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import export_hors_graphe_manifest as exporteur

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "hors_graphe" / "export"
OUTIL = REPO / "scripts" / "export_hors_graphe_manifest.py"

SOURCE = "po@4a2e1b0f"
FORMAT = "export-refs/v1"
MARQUEUR = b"MARQUEUR-CLE-SECRETE-D05-NE-DOIT-JAMAIS-SORTIR"

echecs: list[str] = []
controles = 0


def verifier(condition: bool, libelle: str, detail: str = "") -> None:
    global controles
    controles += 1
    if condition:
        return
    echecs.append(f"{libelle}{(' — ' + detail) if detail else ''}")


def lancer(cas: str, sortie: Path, *supplement: str, racine: Path | None = None,
           references: Path | None = None, source: str = SOURCE,
           empreinte_refs: str | None = None, temoin: bool = True) -> subprocess.CompletedProcess:
    racine = racine if racine is not None else FIXTURE / cas
    references = references if references is not None else racine / "references.json"
    argv = [sys.executable, str(OUTIL),
            "--racine", str(racine),
            "--references", str(references),
            "--source", source,
            "--format", FORMAT,
            "--sortie", str(sortie),
            "--references-sha256", empreinte_refs or hashlib.sha256(references.read_bytes()).hexdigest(),
            "--racine-id", cas]
    if temoin:
        argv.append("--temoin-synthetique")
    argv.extend(supplement)
    return subprocess.run(argv, capture_output=True, text=True)


def cas_nominal(tmp: Path) -> dict:
    a, b = tmp / "a.json", tmp / "b.json"
    r1 = lancer("cas-valide", a)
    r2 = lancer("cas-valide", b)
    verifier(r1.returncode == 0, "cas-valide: sortie 0", r1.stderr.strip()[:200])
    if r1.returncode != 0:
        return {}
    octets_a, octets_b = a.read_bytes(), b.read_bytes()
    verifier(octets_a == octets_b, "deux executions: sorties octet-identiques")
    verifier(hashlib.sha256(octets_a).hexdigest() == hashlib.sha256(octets_b).hexdigest(),
             "deux executions: meme sha256 de sortie")

    manifeste = json.loads(octets_a)
    verifier(manifeste.get("qualification") == "synthetique", "sortie qualifiée comme témoin")
    par_cle = {(e["classe"], e["id"]): e for e in manifeste["entrees"]}

    attendus = {
        ("transcription-native", "tx-temoin-0001"): ("reprise", "presente-et-conforme"),
        ("transcription-native", "tx-temoin-0002"): ("incompatible", "fichier-absent"),
        ("document-blob", "5f0a3c1e-0000-4000-8000-00000000d001"): ("reprise", "presente-et-conforme"),
        ("piece-jointe-message", "5f0a3c1e-0000-4000-8000-00000000a001"): ("reprise", "presente-et-conforme"),
        ("cle-identite", "identity.key"): ("incompatible", "secret-hors-manifeste"),
    }
    for cle, attendu in attendus.items():
        e = par_cle.get(cle)
        verifier(e is not None, f"entree presente: {cle[0]}/{cle[1]}")
        if e is not None:
            verifier((e["disposition"], e["raison"]) == attendu,
                     f"{cle[0]}/{cle[1]}: attendu {attendu}",
                     f"obtenu {(e['disposition'], e['raison'])}")

    orphelins = [e for e in manifeste["entrees"]
                 if e["classe"] == "fichier-non-reference" and e["raison"] == "orphelin"]
    verifier(len(orphelins) == 1, "un orphelin nomme", f"trouves={len(orphelins)}")

    cle = par_cle.get(("cle-identite", "identity.key"))
    if cle:
        verifier(cle["sha256"] is None and cle["taille"] is None,
                 "cle jamais ouverte: ni longueur ni empreinte")

    # Aucun contenu, aucun chemin absolu, aucune valeur secrete.
    texte = octets_a.decode()
    verifier(MARQUEUR.decode() not in texte, "manifeste: aucun octet de cle")
    verifier("Question 1" not in texte and "Reponse une" not in texte,
             "manifeste: aucun contenu de transcription")
    verifier("FICTIF - blob" not in texte, "manifeste: aucun contenu de blob")
    verifier(str(FIXTURE) not in texte, "manifeste: aucun chemin absolu")
    for entree in manifeste["entrees"]:
        chemin = entree["chemin_relatif"]
        verifier(chemin is None or not Path(chemin).is_absolute(),
                 "chemin relatif", str(chemin))

    # La sortie standard ne porte ni contenu ni chemin absolu.
    for flux, nom in ((r1.stdout, "stdout"), (r1.stderr, "stderr")):
        verifier(MARQUEUR.decode() not in flux, f"{nom}: aucune valeur secrete")
        verifier(str(FIXTURE) not in flux, f"{nom}: aucun chemin absolu")
        verifier("Reponse" not in flux and "FICTIF - blob" not in flux,
                 f"{nom}: aucun contenu")
    return manifeste


def cas_instance_non_attestee(tmp: Path) -> None:
    r = lancer("cas-instance-non-attestee", tmp / "instance.json")
    verifier(r.returncode == 0, "instance non attestee: export accepte (cas nomme)", r.stderr.strip()[:200])
    if r.returncode != 0:
        return
    entrees = json.loads((tmp / "instance.json").read_text())["entrees"]
    verifier(len(entrees) == 1, "instance non attestee: une entree")
    if entrees:
        verifier((entrees[0]["disposition"], entrees[0]["raison"]) == ("lecture_seule", "instance-absente"),
                 "instance non attestee: lecture_seule/instance-absente",
                 str((entrees[0]["disposition"], entrees[0]["raison"])))


def cas_refus(tmp: Path) -> None:
    attendus = [
        ("cas-double-id", "double-id", ()),
        ("cas-sans-hash", "procedure-sans-hash", ()),
        ("cas-hors-racine", "hors-racine", ()),
        ("cas-provenance-divergente", "provenance-divergente", ()),
    ]
    for cas, raison, sup in attendus:
        sortie = tmp / f"{cas}.json"
        r = lancer(cas, sortie, *sup)
        verifier(r.returncode == 3, f"{cas}: refus code 3", f"code={r.returncode}")
        verifier(raison in r.stderr, f"{cas}: raison {raison}", r.stderr.strip()[:200])
        verifier(not sortie.exists(), f"{cas}: aucun manifeste ecrit")
        # Deux passes: le refus est aussi deterministe que l'export.
        r2 = lancer(cas, tmp / f"{cas}-2.json", *sup)
        verifier((r.returncode, r.stderr) == (r2.returncode, r2.stderr),
                 f"{cas}: refus identique aux deux passes")

    # Racine absente.
    r = lancer("cas-valide", tmp / "absente.json", racine=tmp / "nulle-part", empreinte_refs="0" * 64)
    verifier(r.returncode == 3 and "provenance-absente" in r.stderr,
             "source absente: provenance-absente", r.stderr.strip()[:200])

    # Provenance non fournie.
    r = lancer("cas-valide", tmp / "sans-source.json", source="   ")
    verifier(r.returncode == 3 and "provenance-absente" in r.stderr,
             "provenance absente: refus", r.stderr.strip()[:200])

    # Sortie dans la source.
    r = lancer("cas-valide", FIXTURE / "cas-valide" / "manifeste-interdit.json")
    verifier(r.returncode == 3 and "hors-racine" in r.stderr,
             "sortie dans la source: refus", r.stderr.strip()[:200])
    verifier(not (FIXTURE / "cas-valide" / "manifeste-interdit.json").exists(),
             "sortie dans la source: aucun fichier ecrit")


def cas_profil_actif(tmp: Path) -> None:
    """Une racine qui EST le profil vivant (profil factice, jamais le vrai)."""
    home = tmp / "home-factice"
    profil = (home / "Library" / "Application Support" / "project-orchestrator") \
        if sys.platform == "darwin" else (home / ".config" / "project-orchestrator")
    (profil / "native-transcripts" / "native-temoin").mkdir(parents=True)
    (profil / "references.json").write_text(
        json.dumps({"schema_version": 1, "source": SOURCE, "format_version": FORMAT,
                    "instances_attestees": ["native-temoin"], "sessions": [],
                    "documents": [], "pieces_jointes": []}) + "\n")
    r = subprocess.run([sys.executable, str(OUTIL), "--temoin-synthetique", "--racine", str(profil),
                        "--references", str(profil / "references.json"),
                        "--source", SOURCE, "--format", FORMAT,
                        "--racine-id", "profil-factice", "--references-sha256", "0" * 64,
                        "--sortie", str(tmp / "profil.json")],
                       env={**os.environ, "HOME": str(home)}, capture_output=True, text=True)
    verifier(r.returncode == 3 and "racine-profil-actif" in r.stderr,
             "racine = profil actif: refus", r.stderr.strip()[:200])
    verifier(not (tmp / "profil.json").exists(), "profil actif: aucun manifeste ecrit")


def cas_publication(tmp: Path) -> None:
    racine = tmp / "copie-publication"
    shutil.copytree(FIXTURE / "cas-valide", racine)
    references = racine / "references.json"
    refs = json.loads(references.read_text())
    refs["racine_id"] = racine.name
    references.write_text(json.dumps(refs))

    externe = tmp / "manifeste-externe.json"
    dans_copie = racine / "sortie-vers-exterieur.json"
    dans_copie.symlink_to(externe)
    r = lancer(racine.name, dans_copie, racine=racine)
    verifier(r.returncode == 3 and "hors-racine" in r.stderr,
             "le parent de sortie dans la copie est refusé malgré le lien sortant")
    verifier(dans_copie.is_symlink() and not externe.exists(), "la copie garde son lien intact")

    alias_parent = tmp / "alias-vers-copie"
    alias_parent.symlink_to(racine, target_is_directory=True)
    r = lancer(racine.name, alias_parent / "sortie.json", racine=racine)
    verifier(r.returncode == 3 and "hors-racine" in r.stderr and not (racine / "sortie.json").exists(),
             "un parent physique dans la copie est refusé")

    cible = tmp / "cible-destination.json"
    cible.write_text("témoin existant", encoding="utf-8")
    externe.symlink_to(cible)
    r = lancer(racine.name, externe, racine=racine)
    verifier(r.returncode == 3 and "sortie-deja-presente" in r.stderr,
             "le nom final ne peut pas être un lien")
    verifier(externe.is_symlink() and cible.read_text(encoding="utf-8") == "témoin existant",
             "la publication ne remplace ni le lien ni sa cible")
    r = lancer(racine.name, cible, racine=racine)
    verifier(r.returncode == 3 and "sortie-deja-presente" in r.stderr
             and cible.read_text(encoding="utf-8") == "témoin existant", "un manifeste déjà présent est intact")
    verifier(not list(tmp.glob(".d05-*")), "aucun fichier temporaire après refus")

    parent = tmp / "parent-original"
    parent.mkdir()
    deplace = tmp / "parent-deplace"
    synchroniser = os.fsync

    def echanger_parent(fd: int) -> None:
        synchroniser(fd)
        parent.rename(deplace)
        parent.symlink_to(racine, target_is_directory=True)

    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with patch.object(os, "fsync", echanger_parent):
            try:
                exporteur.ecrire({}, parent / "sortie.json", parent_fd)
            except exporteur.Refus as e:
                verifier(e.raison == "sortie-indisponible", "parent remplacé après écriture temporaire")
            else:
                verifier(False, "parent remplacé après écriture temporaire")
    finally:
        os.close(parent_fd)
    verifier(not (racine / "sortie.json").exists() and not list(deplace.iterdir()),
             "l'échange du parent ne produit aucune sortie et le temporaire est retiré")

    sans_attestation = tmp / "attestation-reelle-indue.json"
    r = lancer(racine.name, sans_attestation, racine=racine, temoin=False)
    verifier(r.returncode == 3 and "attestation-reelle-indisponible" in r.stderr
             and not sans_attestation.exists(), "le SHA de ses propres références ne permet pas la reprise réelle")
    chemin = str(tmp / "valeur-qui-ne-doit-pas-sortir")
    refs["source"] = chemin
    references.write_text(json.dumps(refs))
    r = lancer(racine.name, sans_attestation, racine=racine, source=chemin)
    verifier(r.returncode == 3 and "provenance-divergente" in r.stderr
             and chemin not in r.stdout + r.stderr and not sans_attestation.exists(),
             "un chemin absolu ne peut pas devenir identifiant de source")


def cas_reprise_attestee(tmp: Path) -> None:
    racine = tmp / "copie-attestee"
    shutil.copytree(FIXTURE / "cas-valide", racine)
    references = racine / "references.json"
    refs = json.loads(references.read_text())
    repris, absent = refs["sessions"]
    transcript = racine / "native-transcripts" / repris["instance"] / f"{repris['transcript_id']}.json"
    refs["racine_id"] = "copie-attestee"
    projet = "5f0a3c1e-0000-4000-8000-00000000b001"
    repris.update(sha256=hashlib.sha256(transcript.read_bytes()).hexdigest(),
                  taille=transcript.stat().st_size, projet=projet)
    absent["projet"] = projet
    document = refs["documents"][0]
    document["projet"] = projet
    piece = refs["pieces_jointes"][0]
    piece["document"] = document["document"]

    def exporter(cas: str, attendu: tuple[str, str], classe: str, ident: str) -> None:
        references.write_text(json.dumps(refs))
        sortie = tmp / f"attestation-{cas}.json"
        r = lancer("copie-attestee", sortie, racine=racine)
        verifier(r.returncode == 0, f"{cas}: export nominal", r.stderr.strip())
        if r.returncode == 0:
            e = next(e for e in json.loads(sortie.read_text())["entrees"]
                     if (e["classe"], e["id"]) == (classe, ident))
            verifier((e["disposition"], e["raison"]) == attendu,
                     f"{cas}: {attendu}", str((e["disposition"], e["raison"])))

    classe = "transcription-native"
    ident = repris["transcript_id"]
    exporter("conforme", ("reprise", "presente-et-conforme"), classe, ident)
    contenu = transcript.read_bytes()
    transcript.write_bytes(b" " + contenu[1:])
    exporter("transcript-divergent", ("incompatible", "hash-divergent"), classe, ident)
    transcript.write_bytes(contenu)
    taille = repris["taille"]
    repris["taille"] += 1
    exporter("taille-transcript-divergente", ("incompatible", "hash-divergent"), classe, ident)
    repris["taille"] = taille
    sha = repris.pop("sha256")
    exporter("transcript-sans-preuve", ("lecture_seule", "empreinte-non-calculable"), classe, ident)
    repris["sha256"] = sha
    refs["racine_id"] = "autre-copie"
    references.write_text(json.dumps(refs))
    refus = tmp / "attestation-racine-divergente.json"
    r = lancer("copie-attestee", refus, racine=racine)
    verifier(r.returncode == 3 and "provenance-divergente" in r.stderr and not refus.exists(),
             "racine hors attestation: refus avant lecture des artefacts", r.stderr.strip())
    refs["racine_id"] = "copie-attestee"

    references.write_text(json.dumps(refs))
    empreinte_refs = hashlib.sha256(references.read_bytes()).hexdigest()
    references.write_text(json.dumps(refs) + "\n")
    refus = tmp / "attestation-empreinte-divergente.json"
    r = lancer("copie-attestee", refus, racine=racine, empreinte_refs=empreinte_refs)
    verifier(r.returncode == 3 and "provenance-divergente" in r.stderr and not refus.exists(),
             "la copie ne se donne pas sa propre attestation", r.stderr.strip())

    classe = "piece-jointe-message"
    ident = piece["piece"]
    document["taille"] += 1
    exporter("document-divergent", ("incompatible", "hash-divergent"), classe, ident)
    document["taille"] -= 1
    piece["document"] = "5f0a3c1e-0000-4000-8000-00000000d002"
    exporter("document-inconnu", ("incompatible", "portee-non-attestee"), classe, ident)
    piece["document"] = document["document"]
    autre_projet = "5f0a3c1e-0000-4000-8000-00000000b002"
    document["projet"] = autre_projet
    exporter("document-autre-projet", ("incompatible", "portee-non-attestee"), classe, ident)
    document["projet"] = projet
    references.write_text(json.dumps(refs))

    dossier = transcript.parent
    fichiers_exclus = {"identity.key", "substrate.wal", "coffre-fictif", "alias.json", "signal.json"}
    (racine / "substrate.wal").write_bytes(b"journal fictif")
    (racine / "coffre-fictif").write_bytes(b"valeur fictive")
    exterieur = tmp / "hors-copie-fictif.json"
    exterieur.write_bytes(b"octets fictifs hors copie")
    (dossier / "alias.json").symlink_to(exterieur)
    if hasattr(os, "mkfifo"):
        os.mkfifo(dossier / "signal.json")
    orphelin = "tx-orphelin-0005.json"
    fichiers_exclus |= {orphelin, exterieur.name}
    ouverts = []
    ouvrir_path = Path.open
    ouvrir_os = os.open

    def controler_ouverture(path: str | Path) -> None:
        nom = Path(path).name
        ouverts.append(nom)
        if nom in fichiers_exclus:
            raise AssertionError(f"ouverture inattendue: {nom}")

    def ouvrir_path_verifie(path: Path, *args, **kwargs):
        controler_ouverture(path)
        return ouvrir_path(path, *args, **kwargs)

    def ouvrir_os_verifie(path, *args, **kwargs):
        controler_ouverture(path)
        return ouvrir_os(path, *args, **kwargs)

    args = Namespace(racine=str(racine), references=str(references), source=SOURCE,
                     format=FORMAT, racine_id="copie-attestee", sortie=str(tmp / "garde.json"),
                     references_sha256=hashlib.sha256(references.read_bytes()).hexdigest())
    try:
        with patch.object(Path, "open", ouvrir_path_verifie), patch.object(os, "open", ouvrir_os_verifie):
            manifeste = exporteur.construire(args, racine)
    except AssertionError as e:
        verifier(False, "lecture limitée aux seules références attestées", str(e))
    else:
        blob = document["sha256"]
        verifier(ouverts.count(blob) == 1, "la pièce ne relit pas le blob", str(ouverts))
        nommes = {e["id"]: e for e in manifeste["entrees"] if e["raison"] == "orphelin"}
        e = nommes.get(f"native-transcripts/{repris['instance']}/{orphelin}")
        verifier(e is not None and e["taille"] is None and e["sha256"] is None,
                 "orphelin: métadonnées uniquement")
        verifier(not any(Path(nom).name in fichiers_exclus - {orphelin} for nom in nommes),
                 "orphelins exclus: liens, types spéciaux, WAL et coffre")

    types_refuses = ["alias"]
    if hasattr(os, "mkfifo"):
        types_refuses.append("signal")
    for ident_refuse in types_refuses:
        repris["transcript_id"] = ident_refuse
        references.write_text(json.dumps(refs))
        args.references_sha256 = hashlib.sha256(references.read_bytes()).hexdigest()
        try:
            with patch.object(Path, "open", ouvrir_path_verifie), patch.object(os, "open", ouvrir_os_verifie):
                exporteur.construire(args, racine)
        except exporteur.Refus as e:
            verifier(e.raison == "fichier-non-regulier", f"référence {ident_refuse}: refus avant ouverture")
        except AssertionError as e:
            verifier(False, f"référence {ident_refuse}: aucune ouverture", str(e))
        else:
            verifier(False, f"référence {ident_refuse}: refus attendu")


def main() -> int:
    if not FIXTURE.is_dir():
        print(f"fixtures absentes: {FIXTURE}")
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="d05-export-")).resolve()
    try:
        manifeste = cas_nominal(tmp)
        cas_instance_non_attestee(tmp)
        cas_refus(tmp)
        cas_profil_actif(tmp)
        cas_publication(tmp)
        cas_reprise_attestee(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"controles={controles} echecs={len(echecs)}")
    if manifeste:
        print("resume " + " ".join(f"{k}={v}" for k, v in manifeste["resume"].items())
              + f" entrees={manifeste['longueur_entrees']}")
    for e in echecs:
        print(f"ECHEC {e}")
    print("OK" if not echecs else f"{len(echecs)} echec(s)")
    return 0 if not echecs else 1


if __name__ == "__main__":
    sys.exit(main())
