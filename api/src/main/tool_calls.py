"""
A tool call as a model writes it between `<tool_call>` and `</tool_call>` (SPEC S1.10). The model's own chat template
asks for one of three forms, and the text itself says which:

- JSON, as Qwen3 and most others: `{"name": ..., "arguments": {...}}`
- tags, as Qwen3-Coder and Qwen3.5: `<function=NAME><parameter=KEY>value</parameter></function>`. The values are
  plain text there, so the tool's schema says which of them is a number, a truth value, a list or an object.
- Gemma 4's own: `call:NAME{KEY:<|"|>text<|"|>,KEY:5}`. Close to JSON, with another quote, keys without one, and nothing
  escaped in a string.
"""
from typing import Any, Dict, List, Optional, Tuple
import json
import re

from .reply_marks import QUOTE

_FUNCTION = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>\s*)?$", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>(.*?)(?=</parameter>|<parameter=|$)", re.S)


_CALL = re.compile(r"call:([^{\s]+)\s*(\{.*\})\s*$", re.S)
_KEY = re.compile(r'\s*([^:,{}\[\]]+?)\s*:')
_BARE = re.compile(r"[^,{}\[\]]+")


class _Gemma4:
    """ Reads one value of a Gemma 4 call from `text` at `at`. Raises ValueError where it is none. """

    def __init__(self, text: str):
        self.text, self.at = text, 0

    def _sees(self, what: str) -> bool:
        while self.at < len(self.text) and self.text[self.at].isspace():
            self.at += 1
        if found := self.text.startswith(what, self.at):
            self.at += len(what)
        return found

    def _string(self) -> str:
        end = self.text.index(QUOTE, self.at)
        out, self.at = self.text[self.at:end], end + len(QUOTE)
        return out

    def _key(self) -> str:
        if self._sees(QUOTE):
            key = self._string()
            if not self._sees(":"):
                raise ValueError("no value")
            return key
        if not (match := _KEY.match(self.text, self.at)):
            raise ValueError("no key")
        self.at = match.end()
        return match[1].strip('"')

    def value(self) -> Any:
        if self._sees(QUOTE):
            return self._string()
        if self._sees("{"):
            return self._items("}", {}, lambda out: out.__setitem__(self._key(), self.value()))
        if self._sees("["):
            return self._items("]", [], lambda out: out.append(self.value()))
        if self._sees('"'):  # a slip into JSON
            out, self.at = json.JSONDecoder(strict=False).raw_decode(self.text, self.at - 1)
            return out
        if not (match := _BARE.match(self.text, self.at)):
            raise ValueError("no value")
        self.at = match.end()
        try:
            return json.loads(match[0])
        except ValueError:
            return None if match[0].strip() == "None" else match[0].strip()

    def _items(self, end: str, out: Any, one) -> Any:
        if self._sees(end):
            return out
        while True:
            one(out)
            if self._sees(end):
                return out
            if not self._sees(","):
                raise ValueError("neither a comma nor the end")

    def whole(self) -> Any:
        out = self.value()
        self._sees("")
        if self.at != len(self.text):
            raise ValueError("more after the end")
        return out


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
    if match := _CALL.match(block):
        try:
            return match[1], _Gemma4(match[2]).whole()
        except (ValueError, RecursionError):
            return None
    try:
        call = json.loads(block)
        name, arguments = call["name"], call.get("arguments", call.get("parameters", {}))
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
    return (name, arguments or {}) if isinstance(name, str) and isinstance(arguments or {}, dict) else None
