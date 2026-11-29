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
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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
           references: Path | None = None, source: str = SOURCE) -> subprocess.CompletedProcess:
    racine = racine if racine is not None else FIXTURE / cas
    references = references if references is not None else racine / "references.json"
    argv = [sys.executable, str(OUTIL),
            "--racine", str(racine),
            "--references", str(references),
            "--source", source,
            "--format", FORMAT,
            "--sortie", str(sortie),
            "--racine-id", cas]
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
    r = lancer("cas-valide", tmp / "absente.json", racine=tmp / "nulle-part")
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
    r = subprocess.run([sys.executable, str(OUTIL), "--racine", str(profil),
                        "--references", str(profil / "references.json"),
                        "--source", SOURCE, "--format", FORMAT,
                        "--sortie", str(tmp / "profil.json"), "--home", str(home)],
                       capture_output=True, text=True)
    verifier(r.returncode == 3 and "racine-profil-actif" in r.stderr,
             "racine = profil actif: refus", r.stderr.strip()[:200])
    verifier(not (tmp / "profil.json").exists(), "profil actif: aucun manifeste ecrit")


def main() -> int:
    if not FIXTURE.is_dir():
        print(f"fixtures absentes: {FIXTURE}")
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="d05-export-"))
    try:
        manifeste = cas_nominal(tmp)
        cas_instance_non_attestee(tmp)
        cas_refus(tmp)
        cas_profil_actif(tmp)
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
