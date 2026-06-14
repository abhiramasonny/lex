from dotenv import load_dotenv
from flask import Flask
import os

from lex import utils

load_dotenv()


def create_app():
    """
    App factory (https://flask.palletsprojects.com/en/2.3.x/patterns/appfactories/)
    """
    app = Flask(__name__)
    app.secret_key = os.environ["SECRET_KEY"]

    # Note: Every module in this app assumes the app context is available and initialized.
    with app.app_context():
        utils.check_env()

        from lex import views

        return app
