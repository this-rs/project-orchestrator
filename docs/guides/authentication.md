# Authentication Guide

Multi-provider JWT-based authentication for the Project Orchestrator HTTP API and WebSocket connections. Supports password login and OIDC providers (Google, Keycloak, Auth0, Azure AD, Okta, etc.).

**Applies to:** HTTP API server (`api_server` binary)
**Does not apply to:** MCP server (`mcp_server` binary, runs locally via stdio)

---

## Overview

Project Orchestrator uses **JWT HS256 tokens** issued after signing in with a password or with an account elsewhere. The security model has two modes:

- **No-auth mode:** If the `auth` section is absent from `config.yaml`, `auth_config` is `None` and ALL requests pass through freely with anonymous claims. This is useful for local development and single-user setups.
- **Auth mode:** If the `auth` section is present, JWT authentication is enforced on all protected routes. The specific providers available depend on which sub-sections are configured.

Key principles:

- **Two ways in:** a password (the root account of the configuration, and the accounts that people register), or an OpenID Connect provider
- **Provider discovery:** `GET /auth/providers` lets the frontend dynamically adapt its login UI based on what is configured
- **JWT tokens** are stateless and short-lived (15 minutes by default). An HttpOnly cookie renews them (7 days by default)
- **Email restrictions** optionally limit access by domain or individual whitelist
- **User registration** can be enabled to allow self-service password account creation
- **WebSocket auth** is decided before the upgrade: by the cookie, or by a one-time ticket
- **MCP server** runs locally over stdio and does not require authentication

---

## Architecture

Both flows end the same way: a short-lived JWT in the body, and the cookie that renews it.

### Flow 1: Password Login

```
Frontend                         Server
   |                                |
   |  1. POST /auth/login           |
   |  { email, password }           |
   | -----------------------------> |
   |                                |  2. Root account of config.yaml,
   |                                |     OR account in the graph
   |                                |  3. Verify bcrypt hash
   |                                |  4. Generate JWT (HS256)
   |  { token, user } + cookie      |
   | <----------------------------- |
   |                                |
   |  5. Authorization: Bearer <token>
   | -----------------------------> |
   |  Protected resource            |
   | <----------------------------- |
```

### Flow 2: An account elsewhere (OIDC)

```
Frontend                    Server                     OIDC Provider
   |                          |                              |
   |  1. GET /auth/oidc       |                              |
   | -----------------------> |                              |
   |  { auth_url: "..." }    |  (built from discovery_url   |
   | <----------------------- |   or explicit endpoints)     |
   |                          |                              |
   |  2. Redirect to provider |                              |
   | -------------------------------------------------------->
   |                          |                              |
   |  3. User authenticates, provider redirects with ?code=...|
   | <--------------------------------------------------------
   |                          |                              |
   |  4. POST /auth/oidc/callback { code: "..." }            |
   | -----------------------> |                              |
   |                          |  5. Exchange code for token  |
   |                          | ---------------------------->|
   |                          |  6. Fetch user info          |
   |                          | ---------------------------->|
   |                          |  { email, name, sub }        |
   |                          | <----------------------------|
   |                          |                              |
   |                          |  7. Upsert user in the graph |
   |                          |  8. Generate JWT (HS256)     |
   |                          |                              |
   |  { token, user } + cookie                               |
   | <----------------------- |                              |
```

With `discovery_url`, the provider is asked where its endpoints are when somebody first signs in, not when the server
starts: a server that starts offline still lets people sign in once the network is back.

An address that the provider says is not verified (`email_verified: false`) is refused: an address gives access here, and
can be the one that decides for everyone.

### JWT Claims

The JWT payload is identical regardless of which provider was used to authenticate:

| Field | Type | Description |
|-------|------|-------------|
| `sub` | UUID | User ID (from the graph, or deterministic UUID for root account) |
| `email` | String | User's email address |
| `name` | String | User's display name |
| `iat` | Unix timestamp | Issued at |
| `exp` | Unix timestamp | Expiration |

### Agent session tokens, and what happens when one expires

A chat session's agent (and, for a third-party CLI, the CLI itself) reaches this
server with a *third* kind of token, minted for it — never taken from the person:

| Token | Carried as | Lifetime | Revocable? |
|---|---|---|---|
| `agent_session` | `PO_AUTH_TOKEN` in the agent's environment | `CHAT_SESSION_TOKEN_EXPIRY_SECS`, default **14400 s (4 h)**, renewed before expiry | yes — `jti` registered while the session lives, revoked when it closes |
| vault | `PO_VAULT_TOKEN`, same value | same value | as of today: **no** (`jti: None` — its only bound is the expiry) |

Three properties surprise people, so they are stated here rather than discovered
in an incident ([#1398](https://github.com/this-rs/project-orchestrator/issues/1398)):

1. **It is minted at spawn and never renewed.** The value is read once at
   startup, and baked into the token when the agent process starts. Raising
   `CHAT_SESSION_TOKEN_EXPIRY_SECS` therefore applies at the next
   start/resume — never to a session already running — and changes nothing for
   the token already in that process's environment. The environment of a process
   cannot be rewritten after `exec`.
2. **Past its lifetime, the session loses every Project Orchestrator call.**
   Notes, decisions, plans, workspaces, the vault, delegation: all of them answer
   `401` with `code: "agent_session_expired"` and a sentence saying that resuming
   the session is the way out. Nothing inside the session recovers it. **Resume
   or relaunch the session from the UI** — the respawn mints a fresh token.
3. **Raising the lifetime is a mitigation, not a fix.** It postpones the wall
   and widens the window in which a stolen token is still accepted. The server
   logs a warning at boot above 7 days. The durable answer is a shorter lifetime
   plus renewal, which is what the issue tracks.

The short version for an operator: if an agent suddenly cannot record anything and
every tool answers 401, check whether the session is older than
`CHAT_SESSION_TOKEN_EXPIRY_SECS` before looking anywhere else.

---

## Configuration

Add the `auth` section to your `config.yaml`. All provider sub-sections are optional -- include only the ones you need:

```yaml
auth:
  jwt_secret: "change-me-to-a-random-32-char-string!"
  access_token_expiry_secs: 900      # 15 minutes (default)
  refresh_token_expiry_secs: 604800  # 7 days (default)

  # ── Root account (always available if configured) ──────────
  root_account:
    email: "admin@example.com"
    name: "Admin"
    password_hash: "$2b$12$..."  # bcrypt hash (or plaintext — hashed at startup with a warning)

  # ── Google OAuth (legacy — still works) ────────────────────
  google_client_id: "YOUR_ID.apps.googleusercontent.com"
  google_client_secret: "YOUR_SECRET"
  google_redirect_uri: "http://localhost:3000/auth/callback"

  # ── Generic OIDC (any provider) ────────────────────────────
  oidc:
    client_id: "your-oidc-client-id"
    client_secret: "your-oidc-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Keycloak"    # shown in the UI (default: "SSO")
    scopes: "openid email profile"  # default
    # Auto-discovery (recommended):
    discovery_url: "https://auth.example.com/realms/main/.well-known/openid-configuration"
    # Or explicit endpoints (if no .well-known support):
    # auth_endpoint: "https://auth.example.com/authorize"
    # token_endpoint: "https://auth.example.com/token"
    # userinfo_endpoint: "https://auth.example.com/userinfo"

  # ── Access control ─────────────────────────────────────────
  allow_registration: true           # allow POST /auth/register (default: false)
  allowed_emails:                    # individual whitelist (optional)
    - "admin@company.com"
    - "dev@company.com"
  allowed_email_domain: "company.com"  # domain restriction (optional)
  frontend_url: "http://localhost:3000"  # restricts CORS origin (optional)
```

### Configuration Fields

#### Common Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `jwt_secret` | Yes | -- | Secret key for HS256 signing (minimum 32 characters) |
| `access_token_expiry_secs` | No | `900` | Lifetime of a token in seconds. `jwt_expiry_secs` is its former name |
| `refresh_token_expiry_secs` | No | `604800` | Lifetime of the cookie that renews it, in seconds (7 days) |
| `allowed_email_domain` | No | `None` | If set, only emails ending with `@<domain>` are allowed |
| `allowed_emails` | No | `None` | Individual email whitelist (works alongside `allowed_email_domain`) |
| `allow_registration` | No | `false` | Enable `POST /auth/register` for self-service account creation |
| `frontend_url` | No | `None` | If set, CORS is restricted to this origin; otherwise allows any origin |

#### Root Account (`root_account`)

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `email` | Yes | -- | Root account login email |
| `name` | Yes | -- | Root account display name |
| `password_hash` | Yes | -- | Bcrypt hash (`$2b$12$...`) or plaintext (auto-hashed at startup) |

#### The account that decides for everyone (`root_email`)

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `root_email` | No | `None` | E-mail of the account that decides for everyone: the settings that apply to all users (the consent for the chats outside any project, the global provider roles, the model policy, the routing) are writable by it and by nobody else. Matched on the e-mail, case-insensitively, so an **OIDC account can be it** — an OIDC user gets a random identifier, which the deterministic identifier of `root_account` can never match. When both are set, both decide. |

Without `root_email` (and without `root_account`) **nobody decides**: those settings answer `403 deciding_account_missing` to everyone, the owner included, and `GET /auth/providers` reports `has_deciding_account: false`. This is the state that a server signing in through OIDC alone falls into when the key is not set (measured 24/11/2026: the consent for the chats outside any project was refused to the owner himself).

The address named here is never claimable: `POST /auth/register` refuses it (`409`), and it never authenticates with a password (`401`) even if a password account carries it — an account recognised by its e-mail would otherwise inherit the decision. The configured `root_account`, which IS a password account, keeps signing in normally.

Name an address that `allowed_email_domain` / `allowed_emails` lets sign in: the server logs a warning at startup when it does not, so the setting does not fail silently.

#### Generic OIDC (`oidc`)

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `client_id` | Yes | -- | OAuth2 client ID from your identity provider |
| `client_secret` | Yes | -- | OAuth2 client secret |
| `redirect_uri` | Yes | -- | Callback URL (must match provider configuration) |
| `discovery_url` | No | `None` | OIDC `.well-known/openid-configuration` URL (auto-discovers endpoints, at the first sign-in) |
| `auth_endpoint` | No | `None` | Authorization endpoint (required if no `discovery_url`) |
| `token_endpoint` | No | `None` | Token endpoint (required if no `discovery_url`) |
| `userinfo_endpoint` | No | `None` | Userinfo endpoint (optional, fetched from discovery if available) |
| `provider_name` | No | `"SSO"` | Human-readable name shown in the frontend UI |
| `provider_key` | No | `None` | Provider key for the frontend wizard (`google`, `keycloak`, `okta`, etc.) |
| `scopes` | No | `"openid email profile"` | OAuth2 scopes to request |

#### Legacy Google OAuth Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `google_client_id` | No | `None` | Deprecated -- use `oidc.client_id` instead |
| `google_client_secret` | No | `None` | Deprecated -- use `oidc.client_secret` instead |
| `google_redirect_uri` | No | `None` | Deprecated -- use `oidc.redirect_uri` instead |

> **Backward compatibility:** If the legacy `google_*` fields are present but no `oidc` section exists, they are automatically mapped to an equivalent OIDC config with Google's well-known endpoints. The `/auth/google` and `/auth/google/callback` routes continue to work.

### Config Modes Summary

| Config State | Behavior |
|-------------|----------|
| No `auth` section at all | **No-auth mode** -- all requests pass through with anonymous claims |
| `auth` present with `root_account`, or with `allow_registration` | Password login via `POST /auth/login` |
| `auth` present with `oidc` | Generic OIDC login via `GET /auth/oidc` + `POST /auth/oidc/callback` |
| `auth` present with `google_*` fields | The same with Google. The `oidc` section wins when both are there |
| `auth` present with `root_account` and a provider | Both are offered |
| `auth` present but no providers configured | Auth is enforced but no way to log in (effectively locked out) |

---

## Setting Up Each Provider

### Password Auth (Root Account)

The simplest setup. No external services needed.

#### Step 1: Generate a bcrypt hash

```bash
# Using htpasswd (Apache utils)
htpasswd -nbBC 12 "" "your-password-here" | cut -d: -f2

# Or using Python
python3 -c "import bcrypt; print(bcrypt.hashpw(b'your-password-here', bcrypt.gensalt(12)).decode())"
```

Alternatively, you can put the plaintext password directly in `password_hash` and the server will hash it at startup (with a warning log).

#### Step 2: Add to config.yaml

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  root_account:
    email: "admin@example.com"
    name: "Admin"
    password_hash: "$2b$12$LJ3m4sFQm1MJoUqoEZnBN.ZhYcKORSVn4nh1qZk6IP6W7yR3xtGPq"
```

> **User registration:** If `allow_registration: true` is set, anyone can create a new password-authenticated account via `POST /auth/register`. Registered users are stored in the graph with bcrypt-hashed passwords. You can restrict registration with `allowed_email_domain` or `allowed_emails`.

### Google OAuth2

#### Step 1: Create a Google Cloud Project

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Click **Select a project** at the top, then **New Project**
3. Enter a project name (e.g., "Project Orchestrator") and click **Create**

#### Step 2: Configure the OAuth Consent Screen

1. Navigate to **APIs & Services > OAuth consent screen**
2. Choose **External** (or **Internal** for Google Workspace organizations)
3. Fill in the required fields:
   - App name
   - User support email
   - Developer contact email
4. Under **Scopes**, add: `openid`, `email`, `profile`
5. Save and continue

#### Step 3: Create OAuth 2.0 Credentials

1. Navigate to **APIs & Services > Credentials**
2. Click **Create Credentials > OAuth 2.0 Client ID**
3. Select **Web application** as the application type
4. Under **Authorized redirect URIs**, add your callback URL:
   - For local development: `http://localhost:3000/auth/callback`
   - For production: `https://your-domain.com/auth/callback`
5. Click **Create**

#### Step 4: Copy Credentials to Config

You can use either the legacy fields or the new OIDC section:

**Legacy (still works):**

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  google_client_id: "123456789-abcdef.apps.googleusercontent.com"
  google_client_secret: "GOCSPX-your-secret-here"
  google_redirect_uri: "http://localhost:3000/auth/callback"
```

**Recommended (OIDC section):**

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  oidc:
    client_id: "123456789-abcdef.apps.googleusercontent.com"
    client_secret: "GOCSPX-your-secret-here"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Google"
    provider_key: "google"
    discovery_url: "https://accounts.google.com/.well-known/openid-configuration"
```

### Generic OIDC (Keycloak, Auth0, Azure AD, Okta, etc.)

Any OpenID Connect-compliant provider can be used. The recommended approach is to provide the `discovery_url` so endpoints are auto-discovered.

#### Keycloak Example

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  oidc:
    client_id: "project-orchestrator"
    client_secret: "your-keycloak-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Keycloak"
    provider_key: "keycloak"
    discovery_url: "https://auth.example.com/realms/main/.well-known/openid-configuration"
```

#### Auth0 Example

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  oidc:
    client_id: "your-auth0-client-id"
    client_secret: "your-auth0-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Auth0"
    provider_key: "auth0"
    discovery_url: "https://your-tenant.auth0.com/.well-known/openid-configuration"
```

#### Azure AD Example

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  oidc:
    client_id: "your-azure-app-id"
    client_secret: "your-azure-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Microsoft"
    provider_key: "microsoft"
    discovery_url: "https://login.microsoftonline.com/{tenant-id}/v2.0/.well-known/openid-configuration"
```

#### Explicit Endpoints (No Discovery)

If your provider does not support `.well-known/openid-configuration`:

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  oidc:
    client_id: "your-client-id"
    client_secret: "your-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    provider_name: "Custom SSO"
    auth_endpoint: "https://sso.example.com/authorize"
    token_endpoint: "https://sso.example.com/token"
    userinfo_endpoint: "https://sso.example.com/userinfo"
```

---

## API Endpoints

### Authentication Routes

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/auth/providers` | Public | Discovery: returns available auth methods |
| `POST` | `/auth/login` | Public | Email/password login |
| `POST` | `/auth/register` | Public | Create a new password account |
| `GET` | `/auth/oidc` | Public | Where to sign in with the provider |
| `POST` | `/auth/oidc/callback` | Public | Exchanges the code of the provider for a session |
| `GET` / `POST` | `/auth/google`, `/auth/google/callback` | Public | First names of the two routes above |
| `POST` | `/auth/oidc/native/begin`, `/auth/oidc/native/complete` | In-process only | The same, from the desktop application |
| `POST` | `/auth/refresh` | Cookie | Another JWT, and another cookie |
| `POST` | `/auth/logout` | Cookie | Revokes the cookie and clears it |
| `POST` | `/auth/ws-ticket` | Cookie or JWT | A one-time ticket that opens a WebSocket |
| `GET` | `/auth/me` | Protected | Returns the authenticated user's profile |
| `GET` / `POST` / `DELETE` | `/auth/mcp-tokens` | Protected | The tokens given to tools; `DELETE` forgets the dead ones |
| `DELETE` | `/auth/mcp-tokens/{jti}` | Protected | Ends one |

All of these but `/auth/me` and `/auth/mcp-tokens` answer `503` after 20 seconds (`PUBLIC_TIMEOUT_SECS`).

---

### GET /auth/providers

Discovery endpoint. Returns which authentication providers are configured so the frontend can adapt its login UI dynamically.

```bash
curl http://localhost:8080/auth/providers
```

**Response (auth configured with password + OIDC):**

```json
{
  "auth_required": true,
  "providers": [
    {
      "id": "password",
      "name": "Email & Password",
      "type": "password"
    },
    {
      "id": "oidc",
      "name": "Google",
      "type": "oidc",
      "native": false,
      "needs_http": true
    }
  ],
  "allow_registration": true,
  "has_deciding_account": true
}
```

`native` says that the desktop application can sign in through the browser of the machine, and comes back on
`native_scheme`; otherwise it `needs_http`. `has_deciding_account` is false when nobody can change the settings of the
whole server.

**Response (no auth section in config -- no-auth mode):**

```json
{
  "auth_required": false,
  "providers": [],
  "allow_registration": false,
  "has_deciding_account": true
}
```

---

### POST /auth/login

Email/password authentication: the root account of `config.yaml`, else an account that somebody registered. Available
when there is a root account, or when registration is open. The answer sets the cookie that renews the token:
`refresh_token=...; HttpOnly; SameSite=Lax; Path=/; Max-Age=...`, with `Secure` when `public_url` is HTTPS.

```bash
curl -X POST http://localhost:8080/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@example.com", "password": "my-password"}'
```

Response:

```json
{
  "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "user": {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "email": "admin@example.com",
    "name": "Admin",
    "picture_url": null,
    "is_root": true
  }
}
```

> **Security:** Nothing reveals whether the email exists. A wrong email and a wrong password get the same `"Invalid email or password"`, and take as long.

---

### POST /auth/register

Create a new password-authenticated account. Only available when `allow_registration` is `true`.

```bash
curl -X POST http://localhost:8080/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "alice@example.com", "password": "at-least-8-chars", "name": "Alice"}'
```

Response:

```json
{
  "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "user": {
    "id": "660a9400-f39c-51e5-b827-557766551111",
    "email": "alice@example.com",
    "name": "Alice",
    "picture_url": null,
    "is_root": false
  }
}
```

Validation rules:
- Name must not be empty
- Email must contain `@` and a valid domain
- Password must be at least 8 characters
- Email must pass the `allowed_email_domain` / `allowed_emails` restrictions (if configured)
- Email must not already have a password account, nor be that of the account that decides for everyone: `409`

The email is kept in lowercase, without spaces around it.

---

### GET /auth/oidc

Where the browser goes to sign in with the configured provider (Google, Keycloak, Auth0, Azure AD, etc.). `?origin=` is
the address of this server that the person comes from, when it is not that of `redirect_uri`: they come back to
`<origin>/auth/callback`. It must be one of the allowed origins, and be given again to the callback.

```bash
curl http://localhost:8080/auth/oidc
```

Response:

```json
{
  "auth_url": "https://auth.example.com/realms/main/protocol/openid-connect/auth?client_id=...&redirect_uri=...&response_type=code&scope=openid+email+profile"
}
```

The address carries a `code_challenge` (PKCE, RFC 7636). What answers it is in the `sign_in` cookie that comes with the
response, for ten minutes: the code opens a session only in the browser that asked for it.

`502` when the provider does not say where its endpoints are; the next request asks it again.

---

### POST /auth/oidc/callback

Exchanges an OIDC authorization code for a JWT token and user info, and sets the cookie as `/auth/login` does.

```bash
curl -X POST http://localhost:8080/auth/oidc/callback \
  -H "Cookie: sign_in=..." \
  -H "Content-Type: application/json" \
  -d '{"code": "abc123...", "origin": "https://po.example.com"}'
```

Response:

```json
{
  "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "user": {
    "id": "770b9500-g49d-62f6-c938-668877662222",
    "email": "bob@example.com",
    "name": "Bob Martin",
    "picture_url": "https://auth.example.com/avatar/bob",
    "is_root": false
  }
}
```

`400` for a code that the provider refuses, or without the cookie of `GET /auth/oidc`; `403` for an address that it says is not verified or that this server does
not let in, `502` when it does not answer.

---

### GET /auth/me

Returns the currently authenticated user's profile. Requires a valid JWT.

```bash
curl http://localhost:8080/auth/me \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..."
```

Response:

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "email": "alice@example.com",
  "name": "Alice Dupont",
  "picture_url": "https://lh3.googleusercontent.com/a/photo",
  "is_root": false
}
```

`is_root` is true for the account that decides for everyone.

---

### POST /auth/refresh

Issues a new JWT for the cookie, whether the previous JWT expired or not. The cookie is good once: the answer sets
another, and the one before is refused from then on (`401`).

```bash
curl -X POST http://localhost:8080/auth/refresh \
  -b "refresh_token=$COOKIE" -c cookies.txt
```

Response:

```json
{
  "token": "eyJhbGciOiJIUzI1NiIs...new-token..."
}
```

An address that `allowed_email_domain` / `allowed_emails` no longer lets in gets `403`.

### POST /auth/logout

Revokes the cookie in the database and clears it in the browser: `204`, also when there was none. When the database
cannot revoke it, the browser still forgets it, and the answer is `500`: a copy of the cookie would still open a session.

### POST /auth/ws-ticket

What opens a WebSocket for a client whose upgrades carry no cookie (the macOS web view, the desktop application).
Authenticated by the cookie, or else by `Authorization: Bearer <token>`.

```json
{ "ticket": "0b0f3c0e-6a39-4a29-9a4c-6f6c2c8f1a11" }
```

The ticket is good once, for 30 seconds: `ws://localhost:8080/ws/events?ticket=...`.

### /auth/mcp-tokens

What a person gives to a tool that calls this server for them over HTTP (`/mcp`).

| Request | Answer |
|---------|--------|
| `POST /auth/mcp-tokens` `{label, expiry_days?, scope?}` | `{token, jti, label, scope, expires_at}`: the token is shown once. 90 days by default, 365 at most. `scope`: [what it can do](#what-a-token-can-do), `400` for one that does not exist. `403` to an agent and to a tool |
| `GET /auth/mcp-tokens` | those of the person, ended ones included: `[{jti, user_id, label, scope, expires_at, created_at, revoked}]` |
| `DELETE /auth/mcp-tokens/{jti}` | `204`: it opens nothing any more. `404` when it is not theirs |
| `DELETE /auth/mcp-tokens` | `{purged}`: forgets those that are revoked or expired |

---

## Route Protection

### Public Routes (no authentication required)

These routes are accessible without a JWT token:

| Path | Purpose |
|------|---------|
| `/health` | Health check |
| `/api/version` | Version of the server, and the next release |
| `/api/setup-status` | Whether the setup wizard was completed |
| `/api/chat/models` | The models that the setup wizard offers |
| `/auth/providers` | Auth provider discovery |
| `/auth/login` | Password login |
| `/auth/register` | User registration |
| `/auth/oidc`, `/auth/google` | OIDC login initiation |
| `/auth/oidc/callback`, `/auth/google/callback` | OIDC code exchange |
| `/auth/refresh`, `/auth/logout`, `/auth/ws-ticket` | The session: authenticated by the cookie |
| `/ws/events`, `/ws/activity`, `/ws/chat/{session_id}`, `/ws/run/{run_id}` | WebSockets (cookie, or `?ticket=`) |
| `/.well-known/oauth-*`, `/oauth/*` | How a program asks for the tools; only with `remote_mcp.enabled` |
| `/hooks/events/{source}/{trigger_id}` | Events from elsewhere, signed; only with `ingress.enabled` |

### Protected Routes (JWT required)

Everything else under `/api/*` requires a valid `Authorization: Bearer <token>` header:

- `/api/projects/*` -- Project management
- `/api/plans/*` -- Plan management
- `/api/tasks/*` -- Task management
- `/api/notes/*` -- Knowledge notes
- `/api/workspaces/*` -- Workspace management
- `/api/code/*` -- Code exploration
- `/api/chat/*` -- Chat session management
- `/auth/me` -- User profile
- `/auth/mcp-tokens` -- The tokens given to tools
- `/hooks/wake`, `/internal/events` -- agent webhook and (deprecated) event receiver

### How the Middleware Works

The `require_auth` middleware runs on every protected route and performs these checks in order:

1. **Auth config present?** If `auth_config` is `None` -> inject anonymous claims and pass through (**no-auth mode**)
2. **Authorization header present?** If missing -> `401 Unauthorized`
3. **Bearer token format?** Must start with `Bearer ` -> `401 Unauthorized`
4. **JWT valid and not expired?** Decoded with HS256 secret -> `401 Unauthorized`
5. **Email domain allowed?** If `allowed_email_domain` is set, email must match -> `403 Forbidden`
6. **Email in whitelist?** If `allowed_emails` is set and domain check fails, check individual whitelist -> `403 Forbidden`
7. **Success:** Claims injected into request extensions for downstream handlers

### No-Auth Mode (Anonymous Claims)

When `auth_config` is `None` (no `auth` section in `config.yaml`), the middleware injects anonymous claims into every request:

| Field | Value |
|-------|-------|
| `sub` | `00000000-0000-0000-0000-000000000000` (nil UUID) |
| `email` | `anonymous@local` |
| `name` | `Anonymous` |

This allows the entire API to function without authentication for local development. The anonymous user ID is deterministic (nil UUID) and consistent across all requests.

---

## Tools Called From Elsewhere (`/mcp`)

A program on another machine (claude.ai, Claude Code) can use the MCP tools of this server in the name of a person. It is off by
default, and nothing here says that it exists.

```yaml
server:
  public_url: "https://po.example.com"   # where this server is, for whoever is elsewhere
remote_mcp:
  enabled: true                          # or REMOTE_MCP_ENABLED=true
  session_ttl_secs: 3600                 # a session that says nothing for that long is over
  rate_limit:                            # of each token
    max_requests: 120
    window_secs: 60
  origin_allowlist: ["https://claude.ai", "https://claude.com"]   # pages of a browser that can call it
```

Put it behind HTTPS: the token goes with each request.

### How a Program Gets a Token

- **It asks a person** (OAuth 2.1, an authorization code with PKCE). Give it the address `https://po.example.com/mcp`: it finds the
  rest by itself (`/.well-known/oauth-protected-resource`, `/.well-known/oauth-authorization-server`), registers
  (`POST /oauth/register`), and opens the page `/oauth/authorize` in the browser of the person. The page says as whom, where the
  answer goes and what is asked; only its button gives a code, good once, for 2 minutes (`POST /oauth/token`). The token lasts 30
  days, and is listed with the others.
- **A person gives it one**: `POST /auth/mcp-tokens`, or the settings screen.

### What a Token Can Do

It acts as the person who gave it, within its scope:

| `scope` | |
|---------|---|
| `mcp:read` | It reads. Whatever writes is refused (`403`), by a tool as by any other route |
| `mcp:read mcp:write` | Both. It is what is given when nothing is asked |

Never, whatever its scope: what [only a person decides](#protected-routes-jwt-required). It plugs in no engine, gives no consent, no
role and no token. It answers a request for a permission in the name of the person, this time or for the session, and never for good.
A person ends it at any time (`DELETE /auth/mcp-tokens/{jti}`), and it opens nothing from the next request on.

### Calling a Tool

`POST /mcp` takes one JSON-RPC message, with `Authorization: Bearer <token>`. `initialize` opens a session, whose id comes in
`Mcp-Session-Id` and goes with what follows.

| Answer | |
|--------|---|
| `401` | No token, or one that opens nothing; `WWW-Authenticate` says where a program asks for one |
| `404` | The session is over, or was never there: open another |
| `403` | The session is somebody else's, or the page that calls is not in `origin_allowlist` |
| `429` | The token has used what it can ask in a minute; `Retry-After` says when to come back |

`DELETE /mcp` ends the session. There is no stream to `GET` (`405`): nothing is sent that was not asked.

---

## WebSocket Authentication

WebSocket connections cannot use HTTP `Authorization` headers (browser limitation). Who connects is known **before** the
upgrade, by one of:

1. the `refresh_token` cookie, which a browser sends with the upgrade when it is at the address of the server;
2. `?ticket=...`, from `POST /auth/ws-ticket`, for a client whose upgrades carry no cookie.

With neither, or with one that opens nothing any more, the answer to the upgrade is `401`. Otherwise the client says `ready`, and
the first message says who connected:

```json
{
  "type": "auth_ok",
  "user": {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "email": "alice@example.com",
    "name": "Alice Dupont"
  }
}
```

```javascript
const { ticket } = await fetch("/auth/ws-ticket", {
  method: "POST",
  credentials: "include",
}).then((r) => r.json());
const ws = new WebSocket(`ws://localhost:8080/ws/events?ticket=${ticket}`);
ws.onopen = () => ws.send("ready");
```

### No-Auth Mode for WebSocket

When `auth_config` is `None`, everybody connects, as the anonymous user (`anonymous@local`, nil UUID).

### Token Expiry During a Stream

Who connects is checked **once**, at the upgrade. The connection stays open when the token or the cookie expires.

---

## Development Without Auth

### MCP Server (stdio)

The MCP server binary (`mcp_server`) communicates over **stdin/stdout** and does not use HTTP. Authentication is not needed and not supported for MCP connections. The MCP server is designed to run locally alongside your AI tool (Claude Code, Cursor, etc.).

### HTTP API Server (No-Auth Mode)

For the HTTP API server, omitting the `auth` section from `config.yaml` activates **no-auth mode**:

| Config State | Behavior |
|-------------|----------|
| `auth` section completely absent | **No-auth mode** -- anonymous claims injected, all routes accessible |
| `auth` section present with providers | Full authentication active |
| `auth` section present, no providers | Auth enforced but no login method available (locked out) |

In no-auth mode, the middleware injects anonymous claims (`anonymous@local`, nil UUID) into every request, so all handlers continue to receive valid `Claims` in their request extensions.

---

## Security Notes

### JWT Secret

- Must be at least **32 characters** long
- Generate a strong random secret: `openssl rand -hex 32`
- Never commit the secret to version control
- Store it in environment variables or a secrets manager in production

### HTTPS

- Always use **HTTPS** in production
- OAuth/OIDC redirect URIs must use HTTPS in production (providers enforce this)
- Set `redirect_uri` values to HTTPS URLs in production config
- Configure `frontend_url` to restrict CORS to your production domain

### Password Security

- Passwords are hashed with **bcrypt** (cost factor 12). Four are compared at a time: a flood of sign-ins does not take every core
- Minimum password length is **8 characters** (enforced at registration)
- Neither the message nor the time of a refused login reveals whether the email exists (prevents user enumeration)
- The root account `password_hash` field accepts plaintext for convenience but logs a warning -- always use a proper bcrypt hash in production

### Email Restrictions

- Use `allowed_email_domain` to restrict access to your organization
- Use `allowed_emails` to whitelist specific individual emails (works in addition to domain restriction)
- An email is allowed if it matches `allowed_email_domain` **OR** is listed in `allowed_emails`
- These checks are applied both at login/registration time (handler) and at every request (middleware)

### Token Rotation

- Rotate the `jwt_secret` periodically
- When you rotate the secret, all existing tokens are immediately invalidated, those of the tools included
- People who hold a cookie get a new token by themselves; to sign everybody out, the cookies have to be revoked too
- The cookies are kept hashed (SHA-256). Those of a person that are used, revoked or expired leave the database the next time that person signs in or renews

### User Data

- User records are stored in the graph with: `id`, `email`, `name`, `picture_url`, `auth_provider`, `external_id`, `password_hash`, `created_at`, `last_login_at`
- The `auth_provider` field distinguishes between `password` and `oidc` accounts
- Password users store a bcrypt hash in `password_hash`; OIDC users store the provider's subject ID in `external_id`
- The root account is never stored in the graph -- it is verified purely from `config.yaml` values in memory

---

## Troubleshooting

### "401 Unauthorized"

- **Missing header:** Ensure you include `Authorization: Bearer <token>` in every request to protected routes
- **Expired token:** Tokens expire after `access_token_expiry_secs` (15 minutes by default). `POST /auth/refresh` gives another for the cookie
- **Invalid token:** The token may have been generated with a different `jwt_secret`. Re-authenticate
- **Malformed header:** The header must be exactly `Bearer <token>` (capital B, one space)

### "403 Forbidden"

- **Auth not configured:** The `auth` section is present but the specific provider you are trying to use is not configured. Check `GET /auth/providers` to see what is available
- **Email domain restriction:** Your email does not match the `allowed_email_domain` or `allowed_emails` whitelist
- **Registration disabled:** `POST /auth/register` returns 403 if `allow_registration` is `false`
- **Password auth not configured:** `POST /auth/login` returns 403 if no `root_account` is defined and registration is closed
- **No deciding account:** a server-wide setting (the consent for the chats outside any project, the global provider roles, the model policy) returns `403 deciding_account_missing` when neither `root_email` nor `root_account` is configured — nobody can write it, the owner included. Set `auth.root_email`, then restart
- **Error message check:** The response body contains a JSON `error` field with the specific reason

### "Invalid email or password"

- The email may not exist or the password is wrong (the error is intentionally vague to prevent user enumeration)
- For the root account, verify the `password_hash` in `config.yaml` matches the password you are using
- For registered users, check that the account was created with `POST /auth/register`

### "OAuth/OIDC code exchange failed"

- **Expired code:** Authorization codes are single-use and expire quickly. Retry the login flow
- **Wrong redirect URI:** The `redirect_uri` in config must exactly match the authorized redirect URI in your provider's console
- **Invalid credentials:** Verify `client_id` and `client_secret` are correct
- **"... does not answer" (502):** the server cannot reach the provider, or the `.well-known/openid-configuration` of `discovery_url`. The logs say why; the next sign-in asks again
- **"... says that this address is not verified" (403):** the person has to confirm their address with the provider first

### WebSocket Disconnects

- **401 on the upgrade:** no `refresh_token` cookie came with it, and no ticket. The macOS web view and cross-origin clients send no cookie: ask `POST /auth/ws-ticket` first
- **"Invalid or expired ticket":** a ticket is good once, for 30 seconds. Ask for another before each connection
- **No-auth mode:** if auth is not configured, nothing is asked. The server sends `auth_ok` with the anonymous user on connect

### CORS Errors

- If `frontend_url` is set, only that origin (plus `tauri://localhost` for the desktop app) is allowed in CORS headers
- For local development with a different port, ensure `frontend_url` matches your frontend's origin exactly
- If `frontend_url` is not set, CORS allows any origin (suitable for development only)

---

## Quick Reference

### Minimal Config: Password Only

```yaml
auth:
  jwt_secret: "local-dev-secret-at-least-32-characters!"
  root_account:
    email: "admin@example.com"
    name: "Admin"
    password_hash: "my-password"  # will be auto-hashed at startup
```

### Minimal Config: OIDC Only

```yaml
auth:
  jwt_secret: "local-dev-secret-at-least-32-characters!"
  oidc:
    client_id: "your-client-id"
    client_secret: "your-secret"
    redirect_uri: "http://localhost:3000/auth/callback"
    discovery_url: "https://auth.example.com/.well-known/openid-configuration"
```

### Full Config: All Providers

```yaml
auth:
  jwt_secret: "$(openssl rand -hex 32)"
  access_token_expiry_secs: 900
  root_account:
    email: "admin@company.com"
    name: "Admin"
    password_hash: "$2b$12$..."
  oidc:
    client_id: "your-client-id"
    client_secret: "your-secret"
    redirect_uri: "https://app.company.com/auth/callback"
    discovery_url: "https://auth.company.com/.well-known/openid-configuration"
    provider_name: "Company SSO"
  allow_registration: true
  allowed_email_domain: "company.com"
  frontend_url: "https://app.company.com"
```

### Common curl Commands

```bash
# Discover available auth providers
curl http://localhost:8080/auth/providers

# Password login
curl -X POST http://localhost:8080/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@example.com", "password": "my-password"}'

# Register a new account (if enabled)
curl -X POST http://localhost:8080/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "alice@example.com", "password": "at-least-8-chars", "name": "Alice"}'

# Get the OIDC login URL
curl http://localhost:8080/auth/oidc

# Exchange an OIDC auth code
curl -X POST http://localhost:8080/auth/oidc/callback \
  -H "Content-Type: application/json" \
  -d '{"code": "abc123..."}'

# Get current user info
curl http://localhost:8080/auth/me \
  -H "Authorization: Bearer $TOKEN"

# Another token, for the cookie that the login set (`-c cookies.txt`)
curl -X POST http://localhost:8080/auth/refresh -b cookies.txt -c cookies.txt

# Access a protected API endpoint
curl http://localhost:8080/api/projects \
  -H "Authorization: Bearer $TOKEN"
```
