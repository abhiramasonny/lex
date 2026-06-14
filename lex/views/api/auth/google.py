import json
import os
import secrets
from pathlib import Path

from flask import current_app, jsonify, redirect, request, session
from google_auth_oauthlib.flow import Flow

from lex.tools.google_docs import SCOPES, get_oauth_token_path, save_oauth_credentials

os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")


def _client_config() -> dict:
    raw_json = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET_JSON", "").strip()
    secrets_file = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRETS_FILE", "").strip()

    if raw_json:
        return json.loads(raw_json)

    if secrets_file:
        path = Path(secrets_file).expanduser()
        return json.loads(path.read_text(encoding="utf-8"))

    raise ValueError(
        "Google OAuth is not configured. Set GOOGLE_OAUTH_CLIENT_SECRETS_FILE "
        "or GOOGLE_OAUTH_CLIENT_SECRET_JSON."
    )


def _redirect_uri() -> str:
    configured = os.environ.get("GOOGLE_OAUTH_REDIRECT_URI", "").strip()
    if configured:
        return configured

    return request.url_root.rstrip("/") + "/api/auth/google/callback"


def _new_flow() -> Flow:
    return Flow.from_client_config(
        _client_config(),
        scopes=SCOPES,
        redirect_uri=_redirect_uri(),
    )


@current_app.route("/api/auth/google/status")
def get_google_auth_status():
    token_path = get_oauth_token_path()
    return (
        jsonify(
            {
                "configured": bool(
                    os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET_JSON")
                    or os.environ.get("GOOGLE_OAUTH_CLIENT_SECRETS_FILE")
                ),
                "connected": token_path.exists(),
                "token_file": str(token_path),
            }
        ),
        200,
    )


@current_app.route("/api/auth/google/start")
def start_google_auth():
    try:
        flow = _new_flow()
    except Exception as error:
        return jsonify({"error": str(error)}), 400

    code_verifier = secrets.token_urlsafe(64)
    flow.code_verifier = code_verifier
    authorization_url, state = flow.authorization_url(
        access_type="offline",
        code_challenge_method="S256",
        include_granted_scopes="true",
        prompt="consent",
    )
    session["google_oauth_state"] = state
    session["google_oauth_code_verifier"] = code_verifier
    return redirect(authorization_url)


@current_app.route("/api/auth/google/callback")
def finish_google_auth():
    state = session.get("google_oauth_state")
    code_verifier = session.get("google_oauth_code_verifier")

    try:
        flow = _new_flow()
        flow.code_verifier = code_verifier
        flow.fetch_token(authorization_response=request.url, state=state)
        save_oauth_credentials(flow.credentials)
        session.pop("google_oauth_state", None)
        session.pop("google_oauth_code_verifier", None)
    except Exception as error:
        return (
            "<h1>Google connection failed</h1>"
            f"<p>{str(error)}</p>"
            "<p>You can close this tab and return to Lex.</p>"
        ), 400

    return (
        "<h1>Google connected</h1>"
        "<p>Lex can now create Google Docs in this Google account.</p>"
        "<p>You can close this tab and return to Lex.</p>"
    ), 200
