import os


def check_env() -> bool:
    """
    Checks that required env variables are available.
    Throws if properties are missing or unusable.
    """
    environ = os.environ

    for prop in [
        "SECRET_KEY",
        "COURT_LISTENER_MAX_RESULTS",
        "COURT_LISTENER_API_URL",
        "COURT_LISTENER_BASE_URL",
        "SEARCH_MAX_QUERIES",
    ]:
        if prop not in environ:
            raise Exception(f"env var {prop} must be defined.")

    return True
