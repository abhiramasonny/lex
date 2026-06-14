from lex.prompts import (
    model_behavior_prompt,
    single_search_extraction_base_prompt,
    text_completion_base_prompt,
    text_completion_history_prompt,
    text_completion_rag_prompt,
)
from lex.tools import agent_tool_bootstrap_specs
from lex.search_targets import search_target_ids
from lex.tools.research import research_tool_bootstrap_specs
from lex.utils.list_available_models import list_available_models


def pick_default_model(available_models: list[str]) -> str:
    """
    Select a default model using the same heuristics as the legacy static UI.
    """
    if "openai/gpt-4-turbo-preview" in available_models:
        return "openai/gpt-4-turbo-preview"

    for model in available_models:
        if model.startswith(("ollama/mixtral", "ollama/mistral")):
            return model

    if available_models:
        return available_models[0]

    return ""


def build_app_consts() -> dict:
    """
    Build the constants used by the UI layer.
    """
    available_models = list_available_models()
    default_model = pick_default_model(available_models)

    return {
        "available_search_targets": search_target_ids(),
        "available_source_tools": research_tool_bootstrap_specs(),
        "available_agent_tools": agent_tool_bootstrap_specs(),
        "available_models": available_models,
        "default_model": default_model,
        "model_behavior_prompt": model_behavior_prompt(),
        "extract_search_statement_prompt": single_search_extraction_base_prompt(),
        "text_completion_base_prompt": text_completion_base_prompt(),
        "text_completion_rag_prompt": text_completion_rag_prompt(),
        "text_completion_history_prompt": text_completion_history_prompt(),
    }
