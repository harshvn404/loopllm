import json

from jsonschema import Draft202012Validator

RESULT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://agentos.local/schemas/result-envelope-v1.json",
    "title": "AgentOSResultEnvelope",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "status",
        "answer",
        "evidence",
        "assumptions",
        "limitations",
        "next_steps",
        "payload",
    ],
    "properties": {
        "schema_version": {"const": "1.0"},
        "status": {"enum": ["completed", "partial", "blocked", "failed"]},
        "answer": {"type": "string", "minLength": 1},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim", "source", "confidence"],
                "properties": {
                    "claim": {"type": "string", "minLength": 1},
                    "source": {"type": "string", "minLength": 1},
                    "confidence": {"enum": ["high", "medium", "low"]},
                },
            },
        },
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "next_steps": {"type": "array", "items": {"type": "string"}},
        "payload": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": ["type", "data"],
            "properties": {
                "type": {"type": "string", "minLength": 1},
                "data": {"type": "object"},
            },
        },
    },
}

RESULT_EXAMPLE = {
    "schema_version": "1.0",
    "status": "completed",
    "answer": "A short human-readable answer goes here.",
    "evidence": [
        {
            "claim": "The claim this source supports",
            "source": "https://example.com/article or tool:calculator",
            "confidence": "high",
        }
    ],
    "assumptions": [],
    "limitations": [],
    "next_steps": [],
    "payload": None,
}

PAYLOAD_EXAMPLE = {
    "type": "competitor_research",
    "data": {
        "alternatives": [
            {
                "name": "Shortcut",
                "pricing": "Free up to 10 users; paid tiers beyond that",
                "evidence": ["https://resources.rework.com/tools/dev-tools/best-linear-alternatives"],
            },
            {
                "name": "Jira",
                "pricing": "Free up to 10 users; Standard ~$8.48/user/mo",
                "evidence": ["https://resources.rework.com/tools/dev-tools/best-linear-alternatives"],
            },
        ]
    },
}

PAYLOAD_SCHEMAS = {
    "competitor_research": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://agentos.local/schemas/payloads/competitor-research-v1.json",
        "type": "object",
        "additionalProperties": False,
        "required": ["alternatives"],
        "properties": {
            "alternatives": {
                "type": "array",
                "minItems": 5,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "pricing", "evidence"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "pricing": {"type": ["string", "null"]},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                    },
                },
            }
        },
    }
}

_RESULT_VALIDATOR = Draft202012Validator(RESULT_SCHEMA)


def _error_messages(validator: Draft202012Validator, data: object, prefix: str = "") -> list[str]:
    messages = []
    for error in validator.iter_errors(data):
        path = ".".join(str(part) for part in error.path)
        location = f"{prefix}{path}" if path else prefix or "root"
        message = error.message
        if len(message) > 300:
            message = message[:297] + "..."
        messages.append(f"{location}: {message}")
    return messages


def validate_result(raw: str) -> list[str]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"]

    messages = _error_messages(_RESULT_VALIDATOR, data)
    if messages:
        return messages

    payload = data["payload"]
    if isinstance(payload, dict):
        payload_schema = PAYLOAD_SCHEMAS.get(payload["type"])
        if payload_schema:
            messages.extend(
                _error_messages(
                    Draft202012Validator(payload_schema),
                    payload["data"],
                    prefix="payload.data.",
                )
            )
    return messages
