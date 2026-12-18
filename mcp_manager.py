#!/usr/bin/env python3
"""MCP server configuration, `~/.gemini/config/mcp_config.json` import, and OAuth / gcloud auth manager."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
import pathlib
import secrets
import shutil
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser

from google.antigravity import types

warnings.filterwarnings("ignore", message=".*No project ID could be determined.*")
logging.getLogger("google.auth._default").setLevel(logging.ERROR)

_LITERT_MCP_SHIM_INSTALLED = False


def install_litert_mcp_compat_shim() -> None:
    """Patches `litert_server._format_openai_tool_call` so lazy `call_mcp_tool` `Arguments` are JSON objects.

    Why this is needed:
    `localharness` defines `call_mcp_tool.parameters.properties.Arguments` without `"type": "object"`.
    Under `litert_lm.ConstrainedDecodingConfig()`, Gemma 4 emits untyped `Arguments` as a JSON-encoded
    string (`"{\\"query\\": ...}"`) rather than a nested JSON object (`{"query": ...}`), causing MCP
    `tools/call` to reject the request with: `Tools Call arguments, if provided, must be a JSON object.`
    Unwrapping stringified JSON `Arguments` in `_format_openai_tool_call` delivers a valid JSON object
    to `localharness` for both root and subagent turns while keeping `conversation_cache_key` consistent.
    """
    global _LITERT_MCP_SHIM_INSTALLED
    if _LITERT_MCP_SHIM_INSTALLED:
        return
    try:
        from google.antigravity.connections.local import litert_server  # type: ignore[import-error]
    except Exception:
        return

    orig_format_tc = litert_server._format_openai_tool_call

    def _coerce_mcp_arguments_field(args_dict: dict[str, Any]) -> dict[str, Any]:
        out = dict(args_dict)
        raw_sub = out.get("Arguments")
        if raw_sub is None or raw_sub == "":
            out["Arguments"] = {}
        elif isinstance(raw_sub, str):
            stripped = raw_sub.strip()
            if not stripped:
                out["Arguments"] = {}
            else:
                try:
                    parsed = json.loads(stripped)
                    out["Arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    out["Arguments"] = {}
        return out

    def _patched_format_openai_tool_call(tc: Any, index: int, timestamp_str: str) -> dict[str, Any]:
        formatted = orig_format_tc(tc, index, timestamp_str)
        try:
            fn = formatted.get("function")
            if isinstance(fn, dict) and fn.get("name") == "call_mcp_tool":
                raw_args_str = fn.get("arguments", "{}")
                parsed_outer = (
                    json.loads(raw_args_str)
                    if isinstance(raw_args_str, str)
                    else (raw_args_str if isinstance(raw_args_str, dict) else {})
                )
                if isinstance(parsed_outer, dict):
                    fixed_outer = _coerce_mcp_arguments_field(parsed_outer)
                    fn["arguments"] = json.dumps(fixed_outer, ensure_ascii=False)
        except Exception:
            pass
        return formatted

    litert_server._format_openai_tool_call = _patched_format_openai_tool_call
    _LITERT_MCP_SHIM_INSTALLED = True


install_litert_mcp_compat_shim()

DEFAULT_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
GLOBAL_AGY_MCP_CONFIG = os.path.expanduser("~/.gemini/config/mcp_config.json")

_GCLOUD_CANDIDATES = (
    "/opt/homebrew/bin/gcloud",
    "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
    os.path.expanduser("~/google-cloud-sdk/bin/gcloud"),
    "/usr/local/bin/gcloud",
    "/usr/bin/gcloud",
)


def find_gcloud_binary() -> str | None:
    """Locates the `gcloud` CLI binary even when `/opt/homebrew/bin` is absent from PATH."""
    found = shutil.which("gcloud")
    if found:
        return found
    for candidate in _GCLOUD_CANDIDATES:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


@dataclass
class McpServerEntry:
    """Normalized configuration for a single MCP server (`stdio` or `http`)."""

    name: str
    transport: str  # "stdio" | "http"
    enabled: bool = True
    eager: bool = False
    timeout_seconds: int | None = 60
    enabled_tools: list[str] | None = None
    disabled_tools: list[str] | None = None

    # Stdio fields
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    # HTTP + Auth fields
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    # auth_type: "none" | "google_credentials" | "gcloud" | "gcloud_id_token" |
    #            "oauth_pkce" | "oauth_client_credentials" | "bearer" | "command"
    auth_type: str = "none"
    quota_project: str | None = None
    scopes: list[str] = field(default_factory=list)
    token_env: str | None = None
    token_command: str | None = None
    oauth: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "transport": self.transport,
            "enabled": self.enabled,
            "eager": self.eager,
        }
        if self.timeout_seconds is not None:
            data["timeout_seconds"] = self.timeout_seconds
        if self.enabled_tools:
            data["enabled_tools"] = self.enabled_tools
        if self.disabled_tools:
            data["disabled_tools"] = self.disabled_tools

        if self.transport == "stdio":
            data["command"] = self.command
            if self.args:
                data["args"] = self.args
            if self.env:
                data["env"] = self.env
        else:
            data["url"] = self.url
            if self.headers:
                data["headers"] = self.headers
            if self.auth_type and self.auth_type != "none":
                data["authProviderType"] = self.auth_type
            if self.quota_project:
                data["quota_project"] = self.quota_project
            if self.scopes:
                data["scopes"] = self.scopes
            if self.token_env:
                data["token_env"] = self.token_env
            if self.token_command:
                data["token_command"] = self.token_command
            if self.oauth:
                data["oauth"] = self.oauth
        return data

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any], *, default_enabled: bool = True) -> "McpServerEntry":
        url = str(raw.get("url") or raw.get("serverUrl") or "").strip()
        cmd = str(raw.get("command") or "").strip()
        transport = str(raw.get("transport") or raw.get("type") or "").strip().lower()
        if transport not in ("stdio", "http"):
            transport = "http" if url and not cmd else "stdio"

        raw_timeout = raw.get("timeout_seconds")
        if raw_timeout is None and isinstance(raw.get("timeout"), (int, float)):
            # Antigravity mcp_config.json uses milliseconds when timeout > 1000 (e.g. 300000)
            t_val = float(raw["timeout"])
            raw_timeout = int(t_val / 1000) if t_val > 1000 else int(t_val)

        oauth_cfg = raw.get("oauth") if isinstance(raw.get("oauth"), dict) else {}
        scopes: list[str] = []
        if isinstance(raw.get("scopes"), list):
            scopes = [str(s) for s in raw["scopes"]]
        elif isinstance(oauth_cfg.get("scopes"), list):
            scopes = [str(s) for s in oauth_cfg["scopes"]]

        auth_type = str(
            raw.get("authProviderType")
            or raw.get("auth_type")
            or ("oauth_pkce" if oauth_cfg and not raw.get("authProviderType") else "none")
        ).strip()

        return cls(
            name=name,
            transport=transport,
            enabled=bool(raw.get("enabled", default_enabled)),
            eager=bool(raw.get("eager", raw.get("force_all_tools_eager", False))),
            timeout_seconds=int(raw_timeout) if raw_timeout else 60,
            enabled_tools=list(raw["enabled_tools"]) if isinstance(raw.get("enabled_tools"), list) else None,
            disabled_tools=list(raw["disabled_tools"]) if isinstance(raw.get("disabled_tools"), list) else None,
            command=cmd,
            args=[str(a) for a in raw.get("args", [])] if isinstance(raw.get("args"), list) else [],
            env={str(k): str(v) for k, v in raw.get("env", {}).items()} if isinstance(raw.get("env"), dict) else {},
            url=url,
            headers={str(k): str(v) for k, v in raw.get("headers", {}).items()}
            if isinstance(raw.get("headers"), dict)
            else {},
            auth_type=auth_type,
            quota_project=str(raw["quota_project"]).strip() if raw.get("quota_project") else None,
            scopes=scopes,
            token_env=str(raw["token_env"]).strip() if raw.get("token_env") else None,
            token_command=str(raw["token_command"]).strip() if raw.get("token_command") else None,
            oauth=dict(oauth_cfg),
        )


# ---------------------------------------------------------------------------
# OAuth 2.1 PKCE, Client Credentials, ADC, & gcloud Credential Resolver
# ---------------------------------------------------------------------------


@dataclass
class ResolvedAuthStatus:
    ok: bool
    headers: dict[str, str] = field(default_factory=dict)
    summary: str = ""
    expires_at: float | None = None


class McpAuthResolver:
    """Resolves HTTP auth headers via Google ADC, `gcloud`, OAuth 2.1 PKCE, Bearer env, or command."""

    def __init__(self, state_dir: str) -> None:
        self.base_dir = pathlib.Path(state_dir).expanduser().resolve()
        self.tokens_path = self.base_dir / "mcp_oauth_tokens.json"

    def _load_token_cache(self) -> dict[str, dict[str, Any]]:
        if not self.tokens_path.is_file():
            return {}
        try:
            data = json.loads(self.tokens_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _save_token_cache(self, cache: dict[str, dict[str, Any]]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tokens_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.tokens_path)

    async def resolve_headers(self, entry: McpServerEntry) -> ResolvedAuthStatus:
        """Asynchronously resolves HTTP headers (including Authorization Bearer) for an MCP server."""
        merged = dict(entry.headers)
        atype = (entry.auth_type or "none").lower()

        if atype in ("none", ""):
            return ResolvedAuthStatus(ok=True, headers=merged, summary="no auth")

        if atype == "google_credentials":
            return await asyncio.to_thread(self._resolve_google_credentials_sync, entry, merged)

        if atype in ("gcloud", "gcloud_id_token"):
            id_tok = atype == "gcloud_id_token"
            return await asyncio.to_thread(self._resolve_gcloud_cli_sync, entry, merged, id_tok)

        if atype == "bearer":
            tok = ""
            if entry.token_env:
                tok = os.environ.get(entry.token_env, "").strip()
            if not tok and isinstance(entry.oauth.get("token"), str):
                tok = entry.oauth["token"].strip()
            if not tok:
                env_hint = entry.token_env or "oauth.token"
                return ResolvedAuthStatus(
                    ok=False,
                    headers=merged,
                    summary=f"missing bearer token ({env_hint})",
                )
            merged["Authorization"] = f"Bearer {tok}"
            return ResolvedAuthStatus(ok=True, headers=merged, summary=f"bearer ({entry.token_env or 'static'})")

        if atype == "command":
            return await asyncio.to_thread(self._resolve_command_sync, entry, merged)

        if atype == "oauth_client_credentials":
            return await asyncio.to_thread(self._resolve_client_credentials_sync, entry, merged)

        if atype == "oauth_pkce":
            return await asyncio.to_thread(self._resolve_stored_pkce_sync, entry, merged)

        return ResolvedAuthStatus(ok=False, headers=merged, summary=f"unknown authProviderType '{atype}'")

    def _resolve_google_credentials_sync(
        self, entry: McpServerEntry, base_headers: dict[str, str]
    ) -> ResolvedAuthStatus:
        """Tries Google Application Default Credentials (`google.auth`) first, then `gcloud` CLI."""
        scopes = entry.scopes or [DEFAULT_CLOUD_PLATFORM_SCOPE]
        try:
            import google.auth
            import google.auth.transport.requests

            creds, default_proj = google.auth.default(scopes=scopes)
            creds.refresh(google.auth.transport.requests.Request())
            token = getattr(creds, "token", None)
            if token:
                headers = dict(base_headers)
                headers["Authorization"] = f"Bearer {token}"
                quota_proj = (
                    entry.quota_project
                    or getattr(creds, "quota_project_id", None)
                    or os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT")
                    or default_proj
                )
                if quota_proj and "x-goog-user-project" not in {k.lower() for k in headers}:
                    headers["x-goog-user-project"] = str(quota_proj)
                exp_ts: float | None = None
                expiry = getattr(creds, "expiry", None)
                if expiry is not None:
                    try:
                        exp_ts = expiry.timestamp()
                    except Exception:
                        exp_ts = None
                proj_note = f", quota={quota_proj}" if quota_proj else ""
                return ResolvedAuthStatus(
                    ok=True,
                    headers=headers,
                    summary=f"ADC OAuth ({proj_note.lstrip(', ') or 'valid'})",
                    expires_at=exp_ts,
                )
        except Exception:
            pass

        # Fallback to `gcloud auth print-access-token`
        return self._resolve_gcloud_cli_sync(entry, base_headers, id_token=False)

    def _resolve_gcloud_cli_sync(
        self,
        entry: McpServerEntry,
        base_headers: dict[str, str],
        id_token: bool = False,
    ) -> ResolvedAuthStatus:
        gcloud = find_gcloud_binary()
        if not gcloud:
            return ResolvedAuthStatus(
                ok=False,
                headers=base_headers,
                summary="neither ADC nor `gcloud` CLI found (run `gcloud auth application-default login`)",
            )
        subcmd = "print-identity-token" if id_token else "print-access-token"
        cmd = [gcloud, "auth", subcmd, "--quiet"]
        if not id_token and entry.scopes:
            cmd.append(f"--scopes={','.join(entry.scopes)}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode != 0 or not proc.stdout.strip():
                err = (proc.stderr or "").strip().splitlines()[-1:] or ["gcloud auth failed"]
                return ResolvedAuthStatus(ok=False, headers=base_headers, summary=err[0][:80])
            token = proc.stdout.strip()
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {token}"

            quota_proj = entry.quota_project or os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT")
            if not quota_proj and not id_token:
                p_proc = subprocess.run(
                    [gcloud, "config", "get-value", "project", "--quiet"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                proj_out = (p_proc.stdout or "").strip()
                if proj_out and proj_out != "(unset)":
                    quota_proj = proj_out
            if quota_proj and "x-goog-user-project" not in {k.lower() for k in headers}:
                headers["x-goog-user-project"] = quota_proj

            kind = "gcloud ID token" if id_token else "gcloud OAuth"
            return ResolvedAuthStatus(
                ok=True,
                headers=headers,
                summary=f"{kind} ({quota_proj or 'active'})",
                expires_at=time.time() + 3300,
            )
        except Exception as exc:
            return ResolvedAuthStatus(ok=False, headers=base_headers, summary=f"gcloud error: {exc}")

    def _resolve_command_sync(
        self, entry: McpServerEntry, base_headers: dict[str, str]
    ) -> ResolvedAuthStatus:
        if not entry.token_command:
            return ResolvedAuthStatus(ok=False, headers=base_headers, summary="missing token_command")
        try:
            proc = subprocess.run(
                entry.token_command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return ResolvedAuthStatus(
                    ok=False,
                    headers=base_headers,
                    summary=f"token_command exited {proc.returncode}",
                )
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {proc.stdout.strip()}"
            return ResolvedAuthStatus(ok=True, headers=headers, summary="command token")
        except Exception as exc:
            return ResolvedAuthStatus(ok=False, headers=base_headers, summary=f"command error: {exc}")

    def _resolve_client_credentials_sync(
        self, entry: McpServerEntry, base_headers: dict[str, str]
    ) -> ResolvedAuthStatus:
        cache = self._load_token_cache()
        cached = cache.get(entry.name, {})
        now = time.time()
        if cached.get("access_token") and float(cached.get("expires_at", 0)) > now + 60:
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {cached['access_token']}"
            return ResolvedAuthStatus(
                ok=True,
                headers=headers,
                summary="OAuth client_credentials (cached)",
                expires_at=float(cached["expires_at"]),
            )

        token_url = str(entry.oauth.get("token_url") or "").strip()
        client_id = str(entry.oauth.get("client_id") or "").strip()
        client_secret = str(
            entry.oauth.get("client_secret")
            or (os.environ.get(str(entry.oauth.get("client_secret_env", "")), ""))
        ).strip()
        if not (token_url and client_id and client_secret):
            return ResolvedAuthStatus(
                ok=False,
                headers=base_headers,
                summary="oauth_client_credentials requires oauth.token_url, client_id, client_secret",
            )

        form: dict[str, str] = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
        if entry.scopes:
            form["scope"] = " ".join(entry.scopes)
        try:
            tok_data = _oauth_token_post(token_url, form)
            access_token = str(tok_data["access_token"])
            expires_in = float(tok_data.get("expires_in", 3600))
            exp_at = now + expires_in
            cache[entry.name] = {"access_token": access_token, "expires_at": exp_at}
            self._save_token_cache(cache)
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {access_token}"
            return ResolvedAuthStatus(
                ok=True,
                headers=headers,
                summary="OAuth client_credentials",
                expires_at=exp_at,
            )
        except Exception as exc:
            return ResolvedAuthStatus(ok=False, headers=base_headers, summary=f"OAuth token error: {exc}")

    def _resolve_stored_pkce_sync(
        self, entry: McpServerEntry, base_headers: dict[str, str]
    ) -> ResolvedAuthStatus:
        cache = self._load_token_cache()
        cached = cache.get(entry.name, {})
        if not cached.get("access_token"):
            return ResolvedAuthStatus(
                ok=False,
                headers=base_headers,
                summary=f"not logged in (run `/mcp login {entry.name}`)",
            )

        now = time.time()
        exp_at = float(cached.get("expires_at", 0))
        if exp_at == 0 or exp_at > now + 90:
            headers = dict(base_headers)
            headers["Authorization"] = f"Bearer {cached['access_token']}"
            return ResolvedAuthStatus(
                ok=True,
                headers=headers,
                summary="OAuth PKCE token",
                expires_at=exp_at or None,
            )

        # Attempt refresh_token grant if expired
        refresh_tok = str(cached.get("refresh_token") or "").strip()
        token_url = str(cached.get("token_url") or entry.oauth.get("token_url") or "").strip()
        client_id = str(cached.get("client_id") or entry.oauth.get("client_id") or "").strip()
        if refresh_tok and token_url and client_id:
            try:
                form = {
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_tok,
                    "client_id": client_id,
                }
                tok_data = _oauth_token_post(token_url, form)
                new_access = str(tok_data["access_token"])
                new_exp = now + float(tok_data.get("expires_in", 3600))
                cached["access_token"] = new_access
                cached["expires_at"] = new_exp
                if tok_data.get("refresh_token"):
                    cached["refresh_token"] = str(tok_data["refresh_token"])
                cache[entry.name] = cached
                self._save_token_cache(cache)
                headers = dict(base_headers)
                headers["Authorization"] = f"Bearer {new_access}"
                return ResolvedAuthStatus(
                    ok=True,
                    headers=headers,
                    summary="OAuth PKCE (refreshed)",
                    expires_at=new_exp,
                )
            except Exception as exc:
                return ResolvedAuthStatus(
                    ok=False,
                    headers=base_headers,
                    summary=f"OAuth refresh failed ({exc}); run `/mcp login {entry.name}`",
                )

        return ResolvedAuthStatus(
            ok=False,
            headers=base_headers,
            summary=f"OAuth token expired (run `/mcp login {entry.name}`)",
        )

    async def run_pkce_browser_login(
        self,
        entry: McpServerEntry,
        on_auth_url: Any | None = None,
        timeout_seconds: float = 180.0,
    ) -> ResolvedAuthStatus:
        """Runs an OAuth 2.1 Authorization Code + S256 PKCE browser flow for an HTTP MCP server."""
        return await asyncio.to_thread(
            self._run_pkce_browser_login_sync, entry, on_auth_url, timeout_seconds
        )

    def _run_pkce_browser_login_sync(
        self,
        entry: McpServerEntry,
        on_auth_url: Any | None,
        timeout_seconds: float,
    ) -> ResolvedAuthStatus:
        auth_url, token_url, reg_url = _discover_oauth_endpoints(entry)
        if not (auth_url and token_url):
            return ResolvedAuthStatus(
                ok=False,
                summary=(
                    "Could not discover OAuth endpoints; set `oauth.authorization_url` "
                    "and `oauth.token_url` in mcp_servers.json."
                ),
            )

        # Bind ephemeral loopback callback server first so redirect_uri port is known
        callback_result: dict[str, str] = {}
        callback_event = threading.Event()

        class _CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                for k, vals in params.items():
                    if vals:
                        callback_result[k] = vals[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<html><body style='font-family:sans-serif;padding:2rem;'>"
                    b"<h2>Gemma 4 TUI: MCP OAuth Complete</h2>"
                    b"<p>You can close this tab and return to your terminal.</p>"
                    b"</body></html>"
                )
                callback_event.set()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        httpd = HTTPServer(("127.0.0.1", 0), _CallbackHandler)
        port = httpd.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"

        client_id = str(entry.oauth.get("client_id") or "").strip()
        if not client_id and reg_url:
            # RFC 7591 Dynamic Client Registration (MCP OAuth 2.1 specification)
            client_id = _register_dynamic_oauth_client(reg_url, redirect_uri, entry.name) or ""
        if not client_id:
            httpd.server_close()
            return ResolvedAuthStatus(
                ok=False,
                summary="OAuth server lacks dynamic registration; set `oauth.client_id` in mcp_servers.json.",
            )

        verifier = secrets.token_urlsafe(48)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        state_nonce = secrets.token_urlsafe(24)

        query: dict[str, str] = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state_nonce,
        }
        if entry.scopes:
            query["scope"] = " ".join(entry.scopes)

        full_authorize_url = f"{auth_url}?{urllib.parse.urlencode(query)}"
        if callable(on_auth_url):
            try:
                on_auth_url(full_authorize_url)
            except Exception:
                pass

        srv_thread = threading.Thread(target=httpd.handle_request, daemon=True)
        srv_thread.start()
        try:
            webbrowser.open(full_authorize_url)
        except Exception:
            pass

        if not callback_event.wait(timeout=timeout_seconds):
            httpd.server_close()
            return ResolvedAuthStatus(ok=False, summary="OAuth browser login timed out.")

        httpd.server_close()
        if callback_result.get("error"):
            return ResolvedAuthStatus(
                ok=False,
                summary=f"OAuth denied: {callback_result.get('error_description') or callback_result['error']}",
            )
        if callback_result.get("state") != state_nonce or not callback_result.get("code"):
            return ResolvedAuthStatus(ok=False, summary="OAuth state mismatch or missing authorization code.")

        form = {
            "grant_type": "authorization_code",
            "code": callback_result["code"],
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "code_verifier": verifier,
        }
        try:
            tok_data = _oauth_token_post(token_url, form)
            access_token = str(tok_data["access_token"])
            expires_in = float(tok_data.get("expires_in", 3600))
            exp_at = time.time() + expires_in
            cache = self._load_token_cache()
            cache[entry.name] = {
                "access_token": access_token,
                "refresh_token": tok_data.get("refresh_token"),
                "expires_at": exp_at,
                "token_url": token_url,
                "client_id": client_id,
            }
            self._save_token_cache(cache)
            headers = dict(entry.headers)
            headers["Authorization"] = f"Bearer {access_token}"
            return ResolvedAuthStatus(
                ok=True,
                headers=headers,
                summary="OAuth PKCE login succeeded",
                expires_at=exp_at,
            )
        except Exception as exc:
            return ResolvedAuthStatus(ok=False, summary=f"OAuth token exchange failed: {exc}")


def _oauth_token_post(token_url: str, form: dict[str, str]) -> dict[str, Any]:
    encoded = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        token_url,
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_json_url(url: str) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _discover_oauth_endpoints(entry: McpServerEntry) -> tuple[str | None, str | None, str | None]:
    auth_url = str(entry.oauth.get("authorization_url") or "").strip() or None
    token_url = str(entry.oauth.get("token_url") or "").strip() or None
    reg_url = str(entry.oauth.get("registration_url") or "").strip() or None
    if auth_url and token_url:
        return auth_url, token_url, reg_url

    parsed = urllib.parse.urlparse(entry.url)
    if not (parsed.scheme and parsed.netloc):
        return auth_url, token_url, reg_url
    origin = f"{parsed.scheme}://{parsed.netloc}"

    # Check RFC 9728 Protected Resource Metadata first, then RFC 8414 Auth Server Metadata
    prm = _fetch_json_url(f"{origin}/.well-known/oauth-protected-resource")
    issuer = origin
    if prm and isinstance(prm.get("authorization_servers"), list) and prm["authorization_servers"]:
        issuer = str(prm["authorization_servers"][0]).rstrip("/")

    meta = _fetch_json_url(f"{issuer}/.well-known/oauth-authorization-server") or _fetch_json_url(
        f"{issuer}/.well-known/openid-configuration"
    )
    if meta:
        auth_url = auth_url or meta.get("authorization_endpoint")
        token_url = token_url or meta.get("token_endpoint")
        reg_url = reg_url or meta.get("registration_endpoint")
    return auth_url, token_url, reg_url


def _register_dynamic_oauth_client(reg_url: str, redirect_uri: str, server_name: str) -> str | None:
    payload = json.dumps(
        {
            "client_name": f"Gemma 4 Antigravity TUI ({server_name})",
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
    ).encode("utf-8")
    try:
        req = urllib.request.Request(
            reg_url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            cid = data.get("client_id")
            return str(cid) if cid else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MCP Server Registry & SDK Config Builder
# ---------------------------------------------------------------------------


class McpConfigStore:
    """Persists MCP server definitions in `<state_dir>/mcp_servers.json` and builds SDK configs."""

    def __init__(self, state_dir: str, workspace: str | None = None) -> None:
        self.base_dir = pathlib.Path(state_dir).expanduser().resolve()
        self.config_path = self.base_dir / "mcp_servers.json"
        self.workspace = pathlib.Path(workspace).expanduser().resolve() if workspace else None
        self.auth_resolver = McpAuthResolver(str(self.base_dir))
        self.last_auth_statuses: dict[str, ResolvedAuthStatus] = {}

    def load_entries(self, extra_config_paths: list[str] | tuple[str, ...] = ()) -> list[McpServerEntry]:
        by_name: dict[str, McpServerEntry] = {}

        # 1. Persistent TUI MCP registry (`~/.gemini/gemma-tui/mcp_servers.json`)
        for name, entry in self._read_config_file(self.config_path, default_enabled=True).items():
            by_name[name] = entry

        # 2. Workspace `.agents/mcp.json` or `.agents/mcp_config.json` (if present)
        if self.workspace:
            for rel in (".agents/mcp.json", ".agents/mcp_config.json"):
                ws_cfg = self.workspace / rel
                if ws_cfg.is_file():
                    for name, entry in self._read_config_file(ws_cfg, default_enabled=True).items():
                        by_name[name] = entry

        # 3. Explicit CLI `--mcp-config <path>` files
        for p in extra_config_paths:
            if p and p.strip():
                cfg_file = pathlib.Path(p).expanduser().resolve()
                for name, entry in self._read_config_file(cfg_file, default_enabled=True).items():
                    by_name[name] = entry

        return list(by_name.values())

    @staticmethod
    def _read_config_file(path: pathlib.Path, *, default_enabled: bool = True) -> dict[str, McpServerEntry]:
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        servers_map = raw.get("mcpServers") if isinstance(raw, dict) and "mcpServers" in raw else raw
        if not isinstance(servers_map, dict):
            return {}
        out: dict[str, McpServerEntry] = {}
        for name, cfg in servers_map.items():
            if isinstance(cfg, dict):
                out[str(name)] = McpServerEntry.from_dict(
                    str(name), cfg, default_enabled=default_enabled
                )
        return out

    def save_entries(self, entries: list[McpServerEntry]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {"mcpServers": {e.name: e.to_dict() for e in entries}}
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.config_path)

    def import_from_file(
        self,
        source_path: str = GLOBAL_AGY_MCP_CONFIG,
        *,
        enable_imported: bool = False,
    ) -> list[str]:
        """Imports servers from `~/.gemini/config/mcp_config.json` without overwriting existing entries."""
        src = pathlib.Path(source_path).expanduser().resolve()
        imported_map = self._read_config_file(src, default_enabled=enable_imported)
        if not imported_map:
            return []

        current = {e.name: e for e in self.load_entries()}
        added_names: list[str] = []
        for name, entry in imported_map.items():
            if name not in current:
                entry.enabled = enable_imported
                current[name] = entry
                added_names.append(name)
        if added_names:
            self.save_entries(list(current.values()))
        return added_names

    async def build_sdk_mcp_servers(
        self,
        entries: list[McpServerEntry],
        *,
        force_enable_names: set[str] | None = None,
    ) -> tuple[list[types.McpServerConfig], list[str]]:
        """Resolves OAuth/gcloud headers and builds `types.McpServerConfig` objects for enabled servers."""
        sdk_configs: list[types.McpServerConfig] = []
        warnings: list[str] = []
        force_set = force_enable_names or set()

        for entry in entries:
            is_active = entry.enabled or (entry.name in force_set)
            if not is_active:
                continue

            if entry.transport == "stdio":
                if not entry.command:
                    warnings.append(f"MCP '{entry.name}': skipped (missing stdio command)")
                    continue
                sdk_configs.append(
                    types.McpStdioServer(
                        name=entry.name,
                        command=entry.command,
                        args=list(entry.args),
                        env=dict(entry.env) if entry.env else None,
                        timeout_seconds=entry.timeout_seconds,
                        enabled_tools=entry.enabled_tools,
                        disabled_tools=entry.disabled_tools,
                        force_all_tools_eager=entry.eager,
                    )
                )
            else:
                if not entry.url:
                    warnings.append(f"MCP '{entry.name}': skipped (missing HTTP url)")
                    continue
                status = await self.auth_resolver.resolve_headers(entry)
                self.last_auth_statuses[entry.name] = status
                if not status.ok:
                    warnings.append(f"MCP '{entry.name}' auth failed: {status.summary}")
                    continue
                sdk_configs.append(
                    types.McpStreamableHttpServer(
                        name=entry.name,
                        url=entry.url,
                        headers=status.headers or None,
                        timeout_seconds=entry.timeout_seconds,
                        enabled_tools=entry.enabled_tools,
                        disabled_tools=entry.disabled_tools,
                        force_all_tools_eager=entry.eager,
                    )
                )
        return sdk_configs, warnings
