"""Parler à un serveur PO, au nom du compte du banc."""
import json
import time
import urllib.error
import urllib.request

# La configuration que `parite.sh` donne au serveur connaît ce compte.
COMPTE = {"email": "banc@example.com", "password": "banc-du-depot"}
JSON = "application/json"
JETON = {}


def demander(methode, url, corps=None, delai=1800, genre=JSON):
    """Le code, la réponse lue comme du JSON quand elle en est, et la durée en millisecondes."""
    rendu = envoyer(methode, url, corps, delai, genre)
    if rendu[0] != 401:
        return rendu
    # Le jeton manque, ou il a expiré.
    racine = "/".join(url.split("/")[:3])
    _, compte, _ = envoyer("POST", f"{racine}/auth/login", COMPTE, delai, JSON)
    JETON["authorization"] = f"Bearer {compte['token']}"
    return envoyer(methode, url, corps, delai, genre)


def envoyer(methode, url, corps, delai, genre):
    donnees = corps if corps is None or isinstance(corps, bytes) else json.dumps(corps).encode()
    requete = urllib.request.Request(url, donnees, {"content-type": genre} | JETON, method=methode)
    debut = time.perf_counter()
    try:
        with urllib.request.urlopen(requete, timeout=delai) as reponse:
            code, texte = reponse.status, reponse.read().decode()
    except urllib.error.HTTPError as erreur:
        code, texte = erreur.code, erreur.read().decode()
    duree = (time.perf_counter() - debut) * 1000
    try:
        return code, json.loads(texte), duree
    except ValueError:
        return code, texte, duree
