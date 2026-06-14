import os

from flask import current_app, jsonify

from lex.utils import list_available_models, get_limiter

@current_app.route("/api/models")
@get_limiter().limit()
def get_models():
    """
    [GET] /api/models

    Returns a JSON list of available / suitable text completion models.
    """
    return jsonify(list_available_models()), 200
