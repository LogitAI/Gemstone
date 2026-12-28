"""
A tool call as a model writes it between `<tool_call>` and `</tool_call>` (SPEC S1.10). The model's own chat template
asks for one of two forms, and the text itself says which:

- JSON, as Qwen3 and most others: `{"name": ..., "arguments": {...}}`
- tags, as Qwen3-Coder and Qwen3.5: `<function=NAME><parameter=KEY>value</parameter></function>`. The values are
  plain text there, so the tool's schema says which of them is a number, a truth value, a list or an object.
"""
from typing import Any, Dict, List, Optional, Tuple
import json
import re

_FUNCTION = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>\s*)?$", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>(.*?)(?=</parameter>|<parameter=|$)", re.S)


def _properties(tools: Optional[List[Dict[str, Any]]], name: str) -> Dict[str, Any]:
    for tool in tools or ():
        function = tool.get("function", tool)
        if isinstance(function, dict) and function.get("name") == name:
            return (function.get("parameters") or {}).get("properties") or {}
    return {}


def _is_text(schema: Any) -> bool:
    """ Whether the schema allows a string, so that a value stays as it was written. """
    if not isinstance(schema, dict):
        return True
    kind = schema.get("type")
    if kind is not None:
        return "string" in (kind if isinstance(kind, list) else [kind])
    if "enum" in schema:
        return all(isinstance(value, str) for value in schema["enum"])
    options = schema.get("anyOf") or schema.get("oneOf")
    return any(_is_text(option) for option in options) if options else True


def _value(text: str, schema: Any) -> Any:
    text = re.sub(r"\A\r?\n|\r?\n\Z", "", text)  # the template puts a value on lines of its own
    if _is_text(schema):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return {"true": True, "false": False, "none": None}.get(text.strip().lower(), text)


def read_call(block: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Tuple[str, Dict[str, Any]]]:
    """ (name, arguments) of the call in `block`, or None when it is not one. """
    block = block.strip()
    if match := _FUNCTION.match(block):
        name, properties = match[1].strip(), _properties(tools, match[1].strip())
        return name, {key.strip(): _value(value, properties.get(key.strip())) for key, value in _PARAMETER.findall(match[2])}
    try:
        call = json.loads(block)
        name, arguments = call["name"], call.get("arguments", call.get("parameters", {}))
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
    return (name, arguments or {}) if isinstance(name, str) and isinstance(arguments or {}, dict) else None
