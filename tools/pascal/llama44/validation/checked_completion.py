"""Opt-in local OpenAI chat client. A failed check yields no answer."""
import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request

from output_checks import unique_fields


class Rejected(ValueError):
    """The request or response failed validation."""


def parse_json(value):
    def invalid_constant(_):
        raise Rejected("non-standard JSON number")
    return json.loads(value, object_pairs_hook=unique_fields, parse_constant=invalid_constant)


def matches_type(value, kind):
    if kind == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    return type(value) is {"string": str, "integer": int, "boolean": bool}[kind]


def contains_excluded(text, excluded):
    for value in excluded:
        if value in text:
            return True
        if re.fullmatch(r"[0-9]{4}", value):
            pattern = r"(?<!\d)" + r"[\s.\-]*".join(value) + r"(?!\d)"
            if re.search(pattern, text):
                return True
    return False


def strings_in(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)
    elif isinstance(value, (str, int, float)):
        yield str(value)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def complete(*, port, model, instruction, facts, input_fields, output_fields,
             expected=None, excluded=(), api_key=None, max_tokens=128, timeout=120):
    """Send only projected facts and return a completed, validated object."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise Rejected("invalid loopback port")
    if type(max_tokens) is not int or max_tokens < 1:
        raise Rejected("invalid token limit")
    if not isinstance(model, str) or not model.strip() or not isinstance(instruction, str) or not instruction.strip():
        raise Rejected("model and instruction are required")
    if not isinstance(facts, dict) or not isinstance(input_fields, (list, tuple)):
        raise Rejected("invalid fact projection")
    if any(not isinstance(key, str) or key not in facts for key in input_fields):
        raise Rejected("missing or invalid input field")
    if len(set(input_fields)) != len(input_fields):
        raise Rejected("duplicate input field")
    if not isinstance(output_fields, dict) or not output_fields or any(
        not isinstance(key, str) or kind not in ("string", "integer", "number", "boolean")
        for key, kind in output_fields.items()
    ):
        raise Rejected("output fields require supported scalar types")
    if not isinstance(excluded, (list, tuple)) or any(not isinstance(v, str) or not v for v in excluded):
        raise Rejected("invalid excluded values")
    if expected is not None and (not isinstance(expected, dict) or any(
        key not in output_fields or not matches_type(value, output_fields[key])
        for key, value in expected.items()
    )):
        raise Rejected("invalid expected output values")

    selected = {key: facts[key] for key in input_fields}
    if any(contains_excluded(value, excluded) for value in (instruction, *strings_in(selected))):
        raise Rejected("excluded value in outgoing input")
    schema = {
        "type": "object",
        "properties": {key: {"type": kind} for key, kind in output_fields.items()},
        "required": list(output_fields),
        "additionalProperties": False,
    }
    request = {
        "model": model, "stream": False, "n": 1, "temperature": 0, "seed": 61,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(selected, ensure_ascii=False, allow_nan=False)},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "checked_output", "strict": True, "schema": schema,
        }},
    }
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]+", api_key):
            raise Rejected("invalid API key format")
        headers["Authorization"] = "Bearer " + api_key
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    message = urllib.request.Request(url, json.dumps(request).encode(), headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(message, timeout=timeout) as response:
            wire = response.read(2_000_001)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise Rejected(f"local API returned HTTP {exc.code}") from None
    except OSError as exc:
        raise Rejected("local API request failed") from exc
    if len(wire) > 2_000_000:
        raise Rejected("API response too large")
    try:
        envelope = parse_json(wire)
        choices = envelope["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise Rejected("expected one response choice")
        choice = choices[0]
        if choice["finish_reason"] != "stop":
            raise Rejected("completion did not stop normally")
        message = choice["message"]
        if message["role"] != "assistant" or any(
            message.get(field) for field in ("tool_calls", "function_call", "refusal")
        ):
            raise Rejected("unexpected assistant response")
        raw = message["content"]
        if not isinstance(raw, str) or contains_excluded(raw, excluded):
            raise Rejected("invalid assistant content")
        answer = parse_json(raw)
    except Rejected:
        raise
    except (ValueError, KeyError, TypeError, RecursionError):
        raise Rejected("malformed API response or JSON content") from None
    if not isinstance(answer, dict) or answer.keys() != output_fields.keys():
        raise Rejected("required or additional output fields differ")
    for key, kind in output_fields.items():
        if not matches_type(answer[key], kind):
            raise Rejected("output field type mismatch")
    if any(contains_excluded(value, excluded) for value in strings_in(answer)):
        raise Rejected("excluded value in output")
    if expected is not None and any(answer[key] != value for key, value in expected.items()):
        raise Rejected("output disagrees with expected facts")
    return answer


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Set PASCAL_CLIENT_API_KEY for authentication. Use expected to check known "
                "values and excluded to block known sensitive values. Only input_fields are sent."),
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="q4")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("request", help="JSON file with instruction, facts, input_fields and output_fields")
    args = parser.parse_args()
    try:
        with open(args.request, "rb") as source:
            request = parse_json(source.read())
        answer = complete(port=args.port, model=args.model, max_tokens=args.max_tokens,
                          api_key=os.environ.get("PASCAL_CLIENT_API_KEY"), **request)
    except Rejected as exc:
        parser.exit(1, f"Checked completion rejected: {exc}\n")
    except (OSError, ValueError, TypeError, RecursionError):
        parser.exit(1, "Checked completion rejected: invalid request or unavailable local API\n")
    print(json.dumps(answer, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
