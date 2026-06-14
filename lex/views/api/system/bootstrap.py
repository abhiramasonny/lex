from flask import current_app, jsonify

from lex.utils import build_app_consts


@current_app.route("/api/bootstrap")
def get_bootstrap():
    """
    [GET] /api/bootstrap

    Returns UI constants required by the frontend.
    """
    return jsonify(build_app_consts()), 200
