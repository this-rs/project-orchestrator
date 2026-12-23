#!/usr/bin/env python3
"""Un service de plongements pour les bancs, sans modèle ni téléchargement.

    vecteurs_d_essai.py <port>

`POST /v1/embeddings`, le format d'OpenAI : chaque texte devient 768 nombres, la somme de soixante-quatre axes par
mot, tirés de l'empreinte du mot. Deux textes qui partagent des mots sont proches, le même texte rend toujours le même
vecteur, et deux textes ne ressemblent jamais autant l'un que l'autre à un troisième : assez pour comparer deux
serveurs, pas pour juger de la pertinence d'une recherche.
"""
import hashlib
import json
import math
import re
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIMENSIONS = 768
MOTS_LUS = 600


@lru_cache(maxsize=None)
def axes(mot):
    """Où un mot pèse, et combien."""
    empreinte = hashlib.shake_256(mot.encode()).digest(64 * 4)
    quatre = (empreinte[debut : debut + 4] for debut in range(0, 64 * 4, 4))
    return [(int.from_bytes(q[:2], "big") % DIMENSIONS, int.from_bytes(q[2:], "big") / 32768 - 1) for q in quatre]


def plonger(texte):
    vecteur = [0.0] * DIMENSIONS
    for mot in re.findall(r"\w+", texte.lower())[:MOTS_LUS]:
        for axe, poids in axes(mot):
            vecteur[axe] += poids
    norme = math.sqrt(sum(x * x for x in vecteur))
    if norme == 0:
        return [1.0] + [0.0] * (DIMENSIONS - 1)
    return [round(x / norme, 6) for x in vecteur]


class Service(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        demande = json.loads(self.rfile.read(int(self.headers["content-length"])))
        textes = demande["input"]
        textes = [textes] if isinstance(textes, str) else textes
        donnees = [{"object": "embedding", "index": n, "embedding": plonger(t)} for n, t in enumerate(textes)]
        usage = {"prompt_tokens": 0, "total_tokens": 0}
        reponse = {"object": "list", "model": demande.get("model"), "data": donnees, "usage": usage}
        corps = json.dumps(reponse).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)


class Serveur(ThreadingHTTPServer):
    # Une synchronisation demande des centaines de plongements à la fois.
    request_queue_size = 4096


if __name__ == "__main__":
    Serveur(("127.0.0.1", int(sys.argv[1])), Service).serve_forever()
