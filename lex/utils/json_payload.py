import ast
import json
import re


class JsonPayloadError(ValueError):
    pass


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise JsonPayloadError("No JSON object start found")

    depth = 0
    in_string = False
    escape = False

    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise JsonPayloadError("No complete JSON object found")


def repair_json_text(text: str) -> str:
    repaired = text.strip()
    repaired = re.sub(r"^```(?:json)?\s*", "", repaired, flags=re.I)
    repaired = re.sub(r"\s*```\s*$", "", repaired)
    repaired = re.sub(r"^\s*\{\s*\{", "{", repaired)
    repaired = re.sub(r"\}\s*\}\s*$", "}", repaired)

    # Some local/OpenAI-compatible models split JSON string boundaries as:
    # " status": " continue" or quote-newline-key. Normalize those boundaries.
    repaired = re.sub(r'"\s+([A-Za-z_][A-Za-z0-9_]*)"\s*:', r'"\1":', repaired)
    repaired = re.sub(
        r':\s*"\s+([^"\n][^"]*?)"',
        lambda match: ': "' + re.sub(r"\s+", " ", match.group(1)).strip() + '"',
        repaired,
    )
    repaired = re.sub(r'"\s*\n+\s*', '"', repaired)
    repaired = re.sub(r'\s*\n+\s*"', '"', repaired)

    return repaired


def parse_json_payload(text: str) -> dict:
    candidates = [
        text,
        repair_json_text(text),
    ]

    for candidate in list(candidates):
        try:
            candidates.append(extract_first_json_object(candidate))
        except Exception:
            pass

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)

        try:
            payload = json.loads(candidate)
        except Exception:
            try:
                payload = ast.literal_eval(candidate)
            except Exception:
                continue

        if isinstance(payload, dict):
            return payload

    raise JsonPayloadError("JSON payload is not a valid object")
