#!/usr/bin/env python3
"""PO 716A68AB native OIDC issuer for the disposable Linux fixture."""

import argparse
import base64
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from hmac import compare_digest
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

import fixture


CLIENT_ID = "po-1343-native-fixture"
PROVIDER = "PO fixture OIDC"
EMAIL = "po1343@example.invalid"
PROFILE = {"sub": "synthetic-po-1343-desktop", "email": EMAIL, "name": "PO Fixture"}
REDIRECT = "holdings.ffs.project-orchestrator:/oidc/callback"
SCOPES = "openid email profile"
MAX_PARAMS = 20
LIFETIME = 300
BASE64URL = re.compile(r"[A-Za-z0-9_-]{43}\Z")
VERIFIER = re.compile(r"[A-Za-z0-9._~-]{43,128}\Z")
COUNTERS = (
    "discovery", "authorize_s256_state_ok", "authorize_rejected", "token_pkce_ok",
    "token_rejected", "userinfo_ok", "userinfo_rejected",
)


class Rejected(Exception):
    pass


@dataclass(frozen=True)
class Grant:
    challenge: str
    deadline: float


def s256(verifier):
    return base64.urlsafe_b64encode(sha256(verifier.encode("ascii")).digest()).decode().rstrip("=")


def fields(raw):
    pairs = parse_qsl(raw, keep_blank_values=True, strict_parsing=True, max_num_fields=MAX_PARAMS)
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Rejected
    return result


def callback(code, state):
    return f"{REDIRECT}?{urlencode({'code': code, 'state': state})}"


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


class Issuer:
    def __init__(self, issuer_url, clock=time.monotonic):
        self.url = issuer_url
        self.clock = clock
        self.client_secret = secrets.token_urlsafe(32)
        self.states = {}
        self.grants = {}
        self.bearers = {}

    def config(self, old_redirect):
        return {
            "jwt_secret": secrets.token_urlsafe(32),
            "access_token_expiry_secs": 25,
            "allowed_emails": [EMAIL],
            "root_email": EMAIL,
            "allow_registration": False,
            "oidc": {
                "provider_key": "custom", "provider_name": PROVIDER, "client_id": CLIENT_ID,
                "client_secret": self.client_secret, "discovery_url": f"{self.url}/.well-known/openid-configuration",
                "redirect_uri": old_redirect, "native_redirect_uri": REDIRECT, "scopes": SCOPES,
            },
        }

    def discovery(self):
        return {
            "issuer": self.url,
            "authorization_endpoint": f"{self.url}/authorize",
            "token_endpoint": f"{self.url}/token",
            "userinfo_endpoint": f"{self.url}/userinfo",
            "response_types_supported": ["code"],
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
            "code_challenge_methods_supported": ["S256"],
        }

    def authorize(self, params):
        state = params.get("state", "")
        challenge = params.get("code_challenge", "")
        if (params.get("client_id") != CLIENT_ID or params.get("redirect_uri") != REDIRECT
                or params.get("response_type") != "code" or params.get("scope") != SCOPES
                or params.get("code_challenge_method") != "S256" or not BASE64URL.fullmatch(state)
                or not BASE64URL.fullmatch(challenge) or "code_verifier" in params):
            raise Rejected
        now = self.clock()
        self.states = {key: end for key, end in self.states.items() if end > now}
        self.grants = {key: grant for key, grant in self.grants.items() if grant.deadline > now}
        if state in self.states or len(self.states) >= 64:
            raise Rejected
        code = secrets.token_urlsafe(32)
        self.states[state] = now + LIFETIME
        self.grants[code] = Grant(challenge, now + LIFETIME)
        return code, state

    def token(self, params):
        verifier = params.get("code_verifier", "")
        secret = params.get("client_secret", "")
        if (params.get("grant_type") != "authorization_code" or params.get("client_id") != CLIENT_ID
                or params.get("redirect_uri") != REDIRECT or not VERIFIER.fullmatch(verifier)
                or not BASE64URL.fullmatch(secret) or not compare_digest(secret, self.client_secret)):
            raise Rejected
        grant = self.grants.get(params.get("code"))
        now = self.clock()
        if grant is None or grant.deadline <= now or not compare_digest(s256(verifier), grant.challenge):
            raise Rejected
        del self.grants[params["code"]]
        bearer = secrets.token_urlsafe(32)
        self.bearers = {key: end for key, end in self.bearers.items() if end > now}
        self.bearers[bearer] = now + LIFETIME
        return {"access_token": bearer, "token_type": "Bearer", "expires_in": LIFETIME}

    def userinfo(self, authorization):
        kind, _, bearer = authorization.partition(" ")
        if kind.lower() != "bearer" or self.bearers.get(bearer, 0) <= self.clock():
            raise Rejected
        return PROFILE.copy()


class FixtureServer(HTTPServer):
    def __init__(self, proof_path, wrong_state_link):
        super().__init__(("127.0.0.1", 0), Handler)
        self.host_header = f"127.0.0.1:{self.server_port}"
        self.issuer = Issuer(f"http://{self.host_header}")
        self.wrong_state_link = wrong_state_link
        self.proof_path = proof_path
        self.proof = dict.fromkeys(COUNTERS, 0)

    def record(self, counter=None):
        if counter:
            self.proof[counter] += 1
        atomic_json(self.proof_path, {"issuer": self.issuer.url, "counts": self.proof})

    def handle_error(self, request, client_address):
        # BaseServer would print the exception and request details.
        return


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, format, *args):
        # The authorization query contains the transaction state.
        return

    def reply(self, status, body, content_type="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body)
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def route(self):
        if self.headers.get("Host") != self.server.host_header or not self.path.startswith("/"):
            raise Rejected
        path = urlsplit(self.path)
        if path.netloc or path.scheme or path.fragment:
            raise Rejected
        return path

    def do_GET(self):
        try:
            path = self.route()
        except (Rejected, ValueError):
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
            return
        issuer = self.server.issuer
        if path.path == "/.well-known/openid-configuration":
            self.server.record("discovery")
            self.reply(HTTPStatus.OK, issuer.discovery())
        elif path.path == "/authorize":
            try:
                code, state = issuer.authorize(fields(path.query))
            except (Rejected, ValueError):
                self.server.record("authorize_rejected")
                self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return
            self.server.record("authorize_s256_state_ok")
            good = escape(callback(code, state), quote=True)
            page = ('<!doctype html><title>PO fixture OIDC</title><h1>PO fixture OIDC</h1>'
                    f'<p>Account: {EMAIL}</p><p><a href="{good}">Continue to Project Orchestrator</a></p>')
            if self.server.wrong_state_link:
                wrong = escape(callback(code, secrets.token_urlsafe(32)), quote=True)
                page += f'<p><a href="{wrong}">Test mismatched state</a></p>'
            self.reply(HTTPStatus.OK, page, "text/html; charset=utf-8")
        elif path.path == "/userinfo":
            try:
                info = issuer.userinfo(self.headers.get("Authorization", ""))
            except Rejected:
                self.server.record("userinfo_rejected")
                self.reply(HTTPStatus.UNAUTHORIZED, {"error": "invalid_token"})
                return
            self.server.record("userinfo_ok")
            self.reply(HTTPStatus.OK, info)
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self):
        try:
            path = self.route()
            if path.path != "/token" or path.query:
                self.reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
            if self.headers.get_content_type() != "application/x-www-form-urlencoded":
                raise Rejected
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise Rejected
            token = self.server.issuer.token(fields(self.rfile.read(size).decode("ascii")))
        except (Rejected, ValueError):
            self.server.record("token_rejected")
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_grant"})
            return
        self.server.record("token_pkce_ok")
        self.reply(HTTPStatus.OK, token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="fresh root printed by fixture.py up")
    parser.add_argument("--negative-state-link", action="store_true")
    args = parser.parse_args()
    fixture.linux()
    root, state = fixture.load(args.root)
    config_path = root / "config" / "project-orchestrator" / "config.yaml"
    if not config_path.resolve().is_relative_to(root) or config_path.is_symlink():
        fixture.refuse("Expected the fixture's own config.yaml.")
    old_redirect = f"http://127.0.0.1:{state['app_port']}/auth/callback"
    proof_path = root / "oidc-proof.json"

    with FixtureServer(proof_path, args.negative_state_link) as server:
        with (root / ".launch.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fixture.refuse("Stop the disposable app before staging fixture OIDC.")
            config = json.loads(config_path.read_text())
            if ("auth" in config or config.get("infra_mode") != "external"
                    or config.get("desktop", {}).get("http_enabled") is not False):
                fixture.refuse("Expected a fresh external-infra fixture with HTTP off and no auth block.")
            config["auth"] = server.issuer.config(old_redirect)
            atomic_json(config_path, config)
            server.record()
        print(f"oidc-ready pid={os.getpid()} issuer={server.issuer.url} proof={proof_path}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
