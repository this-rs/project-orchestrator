"""Répéter la bascule sur une copie de la vraie base : ce que la CI prouve sur une petite (portes G7 à G10).

`NEO4J_URI` et `MEILISEARCH_URL` désignent des copies, jamais ce qui sert ; pour `retour`, un Neo4j et un Meilisearch
vides. Les PO démarrés ici ne font que lire (`serve --read-only`) : ni plan, ni agent, ni déclencheur ne part une
deuxième fois. Le dossier garde leurs journaux, la base Obrain, et ce que chaque étape a mesuré (`repetition.md`)."""
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from rejouer import rejouer
from vecteurs_d_essai import Serveur, Service

SOURCE, COPIE, VECTEURS = 18080, 18081, 18181
CE_QUI_SERT = (":7687", ":7700")
# Ce que PO dit quand il commence à agir de lui-même.
AGIT = ("HeartbeatEngine started", "TriggerEngine booted", "EventReactor started", "MCP federation: restoring")
CONFIGURATION = f"""setup_completed: true
server:
  # La copie est celle de vraies données, et le mot de passe du banc est dans ce dépôt.
  bind_addr: "127.0.0.1"
  serve_frontend: false
# Le compte au nom de qui `serveur_po.py` lit.
auth:
  jwt_secret: {"banc" * 16}
  root_account:
    email: banc@example.com
    name: Banc
    password_hash: banc-du-depot
"""


def refuser_ce_qui_sert(reglages):
    for nom in ("NEO4J_URI", "MEILISEARCH_URL"):
        ou = reglages.get(nom, "").rstrip("/")
        if not ou or ou.endswith(CE_QUI_SERT):
            sys.exit(f"refusé : {nom} doit désigner une copie, sur un autre port que {' ou '.join(CE_QUI_SERT)} ({ou or 'rien'})")


def pris(port):
    with socket.socket() as prise:
        return prise.connect_ex(("127.0.0.1", port)) == 0


def repond(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as reponse:
            return reponse.status == 200
    except (urllib.error.URLError, OSError):
        return False


def fin_du(journal):
    return "son journal, qui finit par\n" + "\n".join(journal.read_text(errors="replace").splitlines()[-30:])


@contextmanager
def serveur(programme, dossier, nom, port, attendu, **reglages):
    """Un PO qui ne fait que lire, dès qu'il répond. Ce que son démarrage a pris, puis sa mémoire quand il s'arrête."""
    journal, mesures = dossier / f"{nom}.log", {"url": f"http://127.0.0.1:{port}"}
    if pris(port):
        sys.exit(f"{nom} : un autre serveur a déjà le port {port}, et répondrait à sa place")
    reglages = os.environ | {"HOME": str(dossier / "maison"), "RUST_LOG": "info"} | reglages
    debut = time.monotonic()
    with open(journal, "wb") as sortie:
        commande = [programme, "serve", "--read-only", "--port", str(port)]
        po = subprocess.Popen(commande, cwd=dossier, env=reglages, stdout=sortie, stderr=subprocess.STDOUT)
    try:
        while not repond(port):
            if po.poll() is not None:
                break
            time.sleep(0.2)
        mesures["secondes"] = time.monotonic() - debut
        if po.returncode is not None or attendu not in journal.read_text(errors="replace"):
            sys.exit(f"{nom} : « {attendu} » n'est pas dans {fin_du(journal)}")
        yield mesures
        if po.poll() is not None:
            sys.exit(f"{nom} : PO s'est arrêté de lui-même. Voir {fin_du(journal)}")
    finally:
        if po.poll() is None:
            # `terminate` le relèverait s'il venait de finir, et sa mémoire ne se saurait plus.
            os.kill(po.pid, signal.SIGTERM)
            _, etat, usage = os.wait4(po.pid, 0)
            po.returncode = os.waitstatus_to_exitcode(etat)
            # En kilo-octets, sauf sur un Mac.
            mesures["octets"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    actes = [acte for acte in AGIT if acte in journal.read_text(errors="replace")]
    if actes:
        sys.exit(f"{nom} : un PO qui ne fait que lire a commencé à agir : {actes}")


def dire(dossier, titre, lignes):
    texte = "\n".join([f"## {titre}", "", *(f"- {ligne}" for ligne in lignes), "", ""])
    with open(dossier / "repetition.md", "a") as rapport:
        rapport.write(texte)
    print(texte)


def taille(chemin):
    return sum(f.stat().st_blocks * 512 for f in chemin.rglob("*") if f.is_file())


def go(octets):
    return f"{octets / 1e9:.1f} Go"


def obrain(base, **autres):
    return {"STORAGE_BACKEND": "obrain", "STORAGE_OBRAIN_PATH": str(base), **autres}


def copier(programme, dossier, _):
    base = dossier / "base"
    servie = "storage backend: obrain"
    with serveur(programme, dossier, "copie", COPIE, servie, **obrain(base, STORAGE_MIGRATION_FROM="default")) as copie:
        pass
    with serveur(programme, dossier, "ouverture", COPIE, servie, **obrain(base)) as ouverture:
        pass
    dire(dossier, "La copie dans Obrain (G7, G8)", [
        f"copier, relire et comparer : {copie['secondes']:.0f} s, {go(copie['octets'])} de mémoire au plus",
        f"sur le disque : {go(taille(base))}",
        f"démarrer ensuite sur Obrain : {ouverture['secondes']:.1f} s, {go(ouverture['octets'])} de mémoire",
    ])
    return 0


def comparer(programme, dossier, journal):
    base = dossier / "base"
    with serveur(programme, dossier, "source", SOURCE, "", STORAGE_BACKEND="default") as source:
        with serveur(programme, dossier, "servie", COPIE, "storage backend: obrain", **obrain(base)) as copie:
            etat = rejouer(source["url"], copie["url"], journal, dossier / "rejeu.md")
    dire(dossier, "Un jour de lectures, sur Neo4j et sur sa copie (G9)", [
        "les deux bases disent la même chose" if etat == 0 else "des divergences, dans `rejeu.md`",
        f"mémoire : {go(source['octets'])} pour PO sur Neo4j, {go(copie['octets'])} sur Obrain",
    ])
    return etat


def dupliquer(base, copie):
    """Une autre base, sans écrire les trous de ses fichiers : à la recopier octet par octet, 26 Go en prenaient 62."""
    sans_les_trous = ["-c"] if sys.platform == "darwin" else ["--sparse=always", "--reflink=auto"]
    subprocess.run(["cp", "-Rp", *sans_les_trous, str(base), str(copie)], check=True)


def revenir(programme, dossier, journal):
    base, temoin, etat = dossier / "base", dossier / "temoin", 0
    if journal:
        # Une base rendue n'est plus servie : une autre tient sa place pour la comparaison.
        dupliquer(base, temoin)
    rendre = {"STORAGE_BACKEND": "default", "STORAGE_OBRAIN_PATH": str(base), "STORAGE_MIGRATION_FROM": "obrain"}
    with serveur(programme, dossier, "rendue", SOURCE, "storage way back: Neo4j holds all", **rendre) as rendue:
        if journal:
            with serveur(programme, dossier, "temoin", COPIE, "storage backend: obrain", **obrain(temoin)) as copie:
                etat = rejouer(rendue["url"], copie["url"], journal, dossier / "rejeu-retour.md")
            shutil.rmtree(temoin)
    lignes = [f"tout rendre, relire et comparer : {rendue['secondes']:.0f} s, {go(rendue['octets'])} de mémoire au plus"]
    if journal:
        lignes += ["le Neo4j rendu dit la même chose qu'Obrain" if etat == 0 else "des divergences, dans `rejeu-retour.md`"]
    dire(dossier, "Le retour à Neo4j (G10)", lignes)
    return etat


ETAPES = {"copie": copier, "lectures": comparer, "retour": revenir}


def repeter(etape, programme, dossier, journal=None):
    if etape not in ETAPES or etape == "copie" and journal or etape == "lectures" and not journal:
        sys.exit(f"une étape parmi {', '.join(ETAPES)} ; `lectures` demande le journal d'un jour, `retour` le relit s'il l'a")
    refuser_ce_qui_sert(os.environ)
    dossier = Path(dossier).resolve()
    (dossier / "maison").mkdir(parents=True, exist_ok=True)
    (dossier / "config.yaml").write_text(CONFIGURATION)
    # Un jour de lectures en a de lourdes, et les deux serveurs doivent comprendre une question de la même façon.
    os.environ.setdefault("HTTP_REQUEST_TIMEOUT_SECS", "1800")
    if "EMBEDDING_PROVIDER" not in os.environ:
        vecteurs = Serveur(("127.0.0.1", VECTEURS), Service)
        threading.Thread(target=vecteurs.serve_forever, daemon=True).start()
        os.environ |= {"EMBEDDING_PROVIDER": "http", "EMBEDDING_URL": f"http://127.0.0.1:{VECTEURS}/v1/embeddings"}
    return ETAPES[etape](str(Path(programme).resolve()), dossier, journal)
