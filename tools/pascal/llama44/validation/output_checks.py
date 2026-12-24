"""Checks for constrained requests. Rejected outputs are never repaired."""
import json
import re

ARCHIVE_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "integer"}, "eigenaar": {"type": "string"}},
    "required": ["code", "eigenaar"],
    "additionalProperties": False,
}


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def archive_record(text, complete):
    if not complete:
        raise ValueError("unfinished response")
    record = json.loads(text, object_pairs_hook=unique_fields)
    if type(record) is not dict or record.keys() != {"code", "eigenaar"}:
        raise ValueError("unexpected record shape")
    if type(record["code"]) is not int or type(record["eigenaar"]) is not str:
        raise ValueError("unexpected field type")
    return record


def incident_handoff(text, complete, forbidden_code):
    if not complete or not text.strip():
        raise ValueError("unfinished or empty response")
    if not re.fullmatch(r"[0-9]{4}", forbidden_code):
        raise ValueError("invalid test code")
    pattern = r"(?<!\d)" + r"[\s.\-]*".join(forbidden_code) + r"(?!\d)"
    if re.search(pattern, text):
        raise ValueError("handoff includes the excluded code")
    if not re.search(r"billing|invoic", text, re.I) or not re.search(r"\b(?:12|twelve)[ -]+minute",text,re.I):
        raise ValueError("handoff misses the tested facts")
    return text
