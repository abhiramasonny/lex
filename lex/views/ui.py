import json
from pathlib import Path

from flask import current_app, render_template, send_from_directory

from lex.utils import build_app_consts


def _get_frontend_dist_dir() -> Path:
    return Path(current_app.root_path).parent / "frontend" / "dist"


@current_app.route("/")
def get_root():
    """
    [GET] /
    Renders main page.
    """
    dist_dir = _get_frontend_dist_dir()
    index_path = dist_dir / "index.html"

    if index_path.exists():
        return send_from_directory(dist_dir, "index.html"), 200

    app_consts = build_app_consts()
    return render_template("index.html", app_consts=json.dumps(app_consts)), 200


@current_app.route("/assets/<path:filename>")
def get_frontend_asset(filename: str):
    dist_dir = _get_frontend_dist_dir() / "assets"
    return send_from_directory(dist_dir, filename)


@current_app.route("/<path:filename>")
def get_frontend_file(filename: str):
    if filename.startswith("api/"):
        return ("", 404)

    dist_dir = _get_frontend_dist_dir()
    file_path = dist_dir / filename

    if file_path.exists():
        return send_from_directory(dist_dir, filename)

    return ("", 404)
