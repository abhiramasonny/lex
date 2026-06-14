import os

from openai import OpenAI


def get_openai_client() -> OpenAI:
    """
    Returns an OpenAI SDK client configured from environment variables.
    Supports OpenAI itself and OpenAI-compatible providers such as OpenRouter.
    """
    default_headers = {}

    if os.environ.get("OPENROUTER_HTTP_REFERER"):
        default_headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]

    if os.environ.get("OPENROUTER_APP_TITLE"):
        default_headers["X-OpenRouter-Title"] = os.environ["OPENROUTER_APP_TITLE"]

    if default_headers:
        return OpenAI(default_headers=default_headers)

    return OpenAI()


def get_openai_model_name(model: str) -> str:
    """
    Convert display model names to provider model names.

    Native OpenAI models are shown in the UI as `openai/{model}` to separate
    them from Ollama. OpenAI-compatible providers use their own model IDs, so
    those must be passed through exactly as configured.
    """
    if os.environ.get("OPENAI_BASE_URL"):
        return model

    return model.replace("openai/", "", 1)
