import json
import os
import re
from html import escape
from io import BytesIO
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseUpload

from lex.tools.base import AgentTool, AgentToolError

DOCS_SCOPE = "https://www.googleapis.com/auth/documents"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"
SCOPES = [DOCS_SCOPE, DRIVE_SCOPE]


class GoogleDocsToolError(AgentToolError):
    """
    Raised when the Google Docs tool is unavailable or fails.
    """


class GoogleDocsCreateTool(AgentTool):
    tool_name = "google_docs.create"
    display_name = "Create Google Doc"
    description = "Create a Google Doc from Lex's answer."
    trigger_guidance = (
        "Choose this only when the user explicitly asks Lex to create, save, export, "
        "draft, or put information into a Google Doc."
    )
    route = "/api/agent-tools/google-docs/create"
    priority = 10

    @staticmethod
    def available() -> bool:
        return is_google_docs_configured()

    @staticmethod
    def execute(payload: dict) -> dict:
        title = str(payload.get("title") or "Lex Research Memo").strip()
        content = str(payload.get("content") or "").strip()
        if not content:
            raise GoogleDocsToolError("No document content provided.")
        return {"document": create_google_doc(title, content)}


def is_google_docs_configured() -> bool:
    return bool(
        get_oauth_token_path().exists()
        or os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET_JSON")
        or os.environ.get("GOOGLE_OAUTH_CLIENT_SECRETS_FILE")
        or os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
        or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    )


def get_oauth_token_path() -> Path:
    configured_path = os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", "").strip()
    if configured_path:
        return Path(configured_path).expanduser()

    return Path.home() / ".config" / "lex" / "google-oauth-token.json"


def save_oauth_credentials(credentials: Credentials) -> None:
    token_path = get_oauth_token_path()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(credentials.to_json(), encoding="utf-8")
    token_path.chmod(0o600)


def _load_oauth_credentials() -> Credentials | None:
    token_path = get_oauth_token_path()
    if not token_path.exists():
        return None

    credentials = Credentials.from_authorized_user_file(str(token_path), scopes=SCOPES)

    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        save_oauth_credentials(credentials)

    if not credentials.valid:
        return None

    return credentials


def _load_service_account_credentials():
    raw_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()

    if not raw_json and not credentials_path:
        return None

    if raw_json:
        try:
            info = json.loads(raw_json)
        except json.JSONDecodeError as error:
            raise GoogleDocsToolError("GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON.") from error

        return service_account.Credentials.from_service_account_info(info, scopes=SCOPES)

    path = Path(credentials_path).expanduser()
    if not path.exists():
        raise GoogleDocsToolError(f"GOOGLE_APPLICATION_CREDENTIALS does not exist: {path}")

    return service_account.Credentials.from_service_account_file(path, scopes=SCOPES)


def _load_credentials():
    credentials = _load_oauth_credentials()
    if credentials:
        return credentials

    credentials = _load_service_account_credentials()
    if credentials:
        return credentials

    raise GoogleDocsToolError(
        "Google Docs is not connected. Visit /api/auth/google/start to connect "
        "your Google account, or configure service-account credentials."
    )


def _share_document(drive_service, document_id: str) -> None:
    share_with = os.environ.get("GOOGLE_DOCS_SHARE_WITH_EMAIL", "").strip()
    if not share_with:
        return

    role = os.environ.get("GOOGLE_DOCS_SHARE_ROLE", "writer").strip() or "writer"

    drive_service.permissions().create(
        fileId=document_id,
        body={
            "type": "user",
            "role": role,
            "emailAddress": share_with,
        },
        fields="id",
        sendNotificationEmail=False,
    ).execute()


def _google_error_message(error: HttpError) -> str:
    try:
        payload = json.loads(error.content.decode("utf-8"))
        details = payload.get("error", {})
        message = details.get("message") or str(error)
    except Exception:
        message = str(error)

    if error.resp.status == 403:
        if "storage quota" in message.lower():
            return (
                "Google rejected the Docs tool because the credential owner has no "
                "available Drive storage quota. With service accounts, this can happen "
                "before the doc can be shared. Use OAuth user credentials instead, or "
                "set GOOGLE_DRIVE_PARENT_FOLDER_ID to a Shared Drive folder where the "
                "service account is allowed to create files."
            )

        return (
            "Google rejected the Docs tool credentials with 403 permission denied: "
            f"{message}. Confirm the Google Docs API and Google Drive API are enabled "
            "on the service-account project, and that the credential belongs to that "
            "project. If this is a Workspace domain, the admin may also need to allow "
            "service-account access."
        )

    return f"Google API error {error.resp.status}: {message}"


def _parse_markdown_table(lines: list[str], index: int) -> tuple[list[list[str]], int] | None:
    if index + 1 >= len(lines):
        return None

    header = lines[index].strip()
    separator = lines[index + 1].strip()

    if not header.startswith("|") or not header.endswith("|"):
        return None

    if not re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", separator):
        return None

    table_lines = [header]
    cursor = index + 2

    while cursor < len(lines):
        line = lines[cursor].strip()
        if not line.startswith("|") or not line.endswith("|"):
            break
        table_lines.append(line)
        cursor += 1

    rows = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)

    column_count = max(len(row) for row in rows)
    rows = [row + [""] * (column_count - len(row)) for row in rows]
    return rows, cursor


def _markdown_to_html(markdown: str) -> str:
    html_parts = [
        "<!doctype html>",
        "<html>",
        '<head><meta charset="utf-8"></head>',
        "<body>",
    ]
    lines = markdown.splitlines()
    line_index = 0
    in_list = False

    while line_index < len(lines):
        line = lines[line_index].rstrip()
        stripped = line.strip()

        if not stripped:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            line_index += 1
            continue

        table = _parse_markdown_table(lines, line_index)
        if table:
            if in_list:
                html_parts.append("</ul>")
                in_list = False

            rows, next_index = table
            html_parts.append('<table border="1" cellspacing="0" cellpadding="4">')
            for row_index, row in enumerate(rows):
                tag = "th" if row_index == 0 else "td"
                html_parts.append("<tr>")
                for cell in row:
                    html_parts.append(f"<{tag}>{escape(cell)}</{tag}>")
                html_parts.append("</tr>")
            html_parts.append("</table>")
            line_index = next_index
            continue

        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        numbered_match = re.match(r"^\d+\.\s+(.+)$", stripped)

        if heading_match:
            if in_list:
                html_parts.append("</ul>")
                in_list = False

            level = len(heading_match.group(1))
            html_parts.append(f"<h{level}>{escape(heading_match.group(2).strip())}</h{level}>")
        elif bullet_match:
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{escape(bullet_match.group(1).strip())}</li>")
        elif numbered_match:
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{escape(numbered_match.group(1).strip())}</li>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<p>{escape(stripped)}</p>")

        line_index += 1

    if in_list:
        html_parts.append("</ul>")

    html_parts.extend(["</body>", "</html>"])
    return "\n".join(html_parts)


def create_google_doc(title: str, content: str) -> dict:
    title = (title or "Lex Research Memo").strip()[:180]
    content = (content or "").strip()

    if not title:
        title = "Lex Research Memo"

    if not content:
        raise GoogleDocsToolError("Cannot create an empty Google Doc.")

    credentials = _load_credentials()
    drive_service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    parent_folder_id = os.environ.get("GOOGLE_DRIVE_PARENT_FOLDER_ID", "").strip()
    file_metadata = {
        "name": title,
        "mimeType": "application/vnd.google-apps.document",
    }

    if parent_folder_id:
        file_metadata["parents"] = [parent_folder_id]

    try:
        html = _markdown_to_html(content)
        media = MediaIoBaseUpload(
            BytesIO(html.encode("utf-8")),
            mimetype="text/html",
            resumable=False,
        )
        document = (
            drive_service.files()
            .create(
                body=file_metadata,
                media_body=media,
                fields="id,name,webViewLink",
                supportsAllDrives=True,
            )
            .execute()
        )
        document_id = document["id"]

        _share_document(drive_service, document_id)
    except HttpError as error:
        raise GoogleDocsToolError(_google_error_message(error)) from error

    return {
        "id": document_id,
        "title": title,
        "url": document.get("webViewLink")
        or f"https://docs.google.com/document/d/{document_id}/edit",
    }
