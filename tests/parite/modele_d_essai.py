#!/usr/bin/env python3
"""Un modèle de langage pour les bancs : il répond toujours la même chose, par le protocole d'OpenAI.

    modele_d_essai.py <port>

Il commence chaque tour par un outil, celui qui liste les projets de PO, puis il conclut : une conversation
qui passe par lui laisse un message, un appel d'outil, son résultat et une réponse. L'outil qu'on lui impose,
ou le seul qu'on lui offre, il l'appelle : c'est ainsi que PO vérifie qu'un modèle sait le faire.
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELE = "essai"
REPONSE = "Le journal est écrit avant les index : la reprise finit ce qui est coupé."


def outil(demande):
    """L'outil à appeler, et de quoi le remplir."""
    outils = {o["function"]["name"]: o["function"] for o in demande.get("tools") or []}
    impose = demande.get("tool_choice")
    if isinstance(impose, dict):
        nom = impose["function"]["name"]
    elif len(outils) == 1:
        nom = next(iter(outils))
    else:
        nom = next((nom for nom in outils if re.search(r"orchestrator.*project$", nom)), None)
        return nom, {"action": "list"}
    champs = outils[nom].get("parameters", {}).get("properties", {})
    exemples = {"string": "essai", "integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}
    return nom, {cle: c.get("enum", [exemples.get(c.get("type"))])[0] for cle, c in champs.items()}


def tour(demande):
    """Les morceaux de la réponse à cette demande, et ce qui la finit."""
    messages = demande.get("messages") or [{}]
    nom, arguments = outil(demande) if messages[-1].get("role") != "tool" else (None, None)
    if nom is None:
        moitie = len(REPONSE) // 2
        return [{"role": "assistant", "content": REPONSE[:moitie]}, {"content": REPONSE[moitie:]}], "stop"
    appel = {"index": 0, "id": f"appel_{len(messages)}", "type": "function"}
    appel["function"] = {"name": nom, "arguments": json.dumps(arguments)}
    return [{"role": "assistant", "content": None, "tool_calls": [appel]}], "tool_calls"


class Service(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def repondre(self, corps, genre="application/json"):
        self.send_response(200)
        self.send_header("content-type", genre)
        self.send_header("content-length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def do_GET(self):
        modeles = [{"id": MODELE, "object": "model", "created": 0, "owned_by": "banc", "context_length": 200000}]
        self.repondre(json.dumps({"object": "list", "data": modeles}).encode())

    def do_POST(self):
        demande = json.loads(self.rfile.read(int(self.headers["content-length"])))
        morceaux, fin = tour(demande)
        usage = {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}
        usage |= {"prompt_tokens_details": {"cached_tokens": 5}, "completion_tokens_details": {"reasoning_tokens": 3}}
        tete = {"id": "essai", "created": 0, "model": MODELE}
        if not demande.get("stream"):
            message = {"role": "assistant", "content": "".join(m.get("content") or "" for m in morceaux) or None}
            appels = [a for m in morceaux for a in m.get("tool_calls") or []]
            message |= {"tool_calls": appels} if appels else {}
            choix = [{"index": 0, "message": message, "finish_reason": fin}]
            self.repondre(json.dumps({**tete, "object": "chat.completion", "choices": choix, "usage": usage}).encode())
            return
        envois = [{"choices": [{"index": 0, "delta": m, "finish_reason": None}]} for m in morceaux]
        envois.append({"choices": [{"index": 0, "delta": {}, "finish_reason": fin}]})
        envois.append({"choices": [], "usage": usage})
        lignes = [json.dumps({**tete, "object": "chat.completion.chunk", **e}) for e in envois] + ["[DONE]"]
        self.repondre("".join(f"data: {ligne}\n\n" for ligne in lignes).encode(), "text/event-stream")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Service).serve_forever()
