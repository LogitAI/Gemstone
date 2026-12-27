"""
What a later prompt shows of a stored tool result (SPEC S1.6).

The client's history holds `<cached_result:ID>`, and the session holds the result. In the turn of the call the model
reads all of it. In later turns a small model given only the placeholder does not fetch the result and makes one up,
so a short result stands there as it did, and a long one with its beginning. What was chosen for a result is written
into `views` and never changes back, so the prompt keeps the beginning the KV cache knows.
"""
from json import dumps
from typing import Callable, Dict, List, Optional
import re
import sys

from .history import clean_text

SHORT = 1024  # tokens; everything but web pages and forecasts of two weeks (agent proposal, approved by the owner)
SHORT_ON_PHONES = 512  # for now: Qwen3-0.6B's KV cache takes some 0.2 MB for each token in float32
FIRST_LINE = 40  # tokens that are left of a result when the room gets tight
ANSWER = 1024  # tokens kept free for an answer without a limit

_PLACEHOLDER = re.compile(r"<cached_result:([^>\s]+)>")


def on_a_phone() -> bool:
    return sys.platform in ("android", "ios") or hasattr(sys, "getandroidapilevel")


def as_text(result) -> str:
    return clean_text(result if isinstance(result, str) else dumps(result, default=str, ensure_ascii=False))


def token_counter(engine) -> Callable[[str], int]:
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return lambda text: len(text) // 3
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def beginning(text: str, most: int, count: Callable[[str], int]) -> str:
    """ The first `most` tokens of `text` at most, up to the end of a line, or of a word where a line is long. """
    low, high = 0, min(len(text), most * 16)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= most:
            low = middle
        else:
            high = middle - 1
    if low == len(text):
        return text
    kept = text[:low]
    for end in ("\n", " "):
        cut = kept.rfind(end)
        if cut > low * 3 // 4:
            return kept[:cut].rstrip()
    return kept


def _cut(call_id: str, text: str, kept: str) -> str:
    if kept == text:
        return text
    return f"{kept}\n[Only the beginning. Call get_cache_data with <cached_result:{call_id}> for all of it.]"


def show_results(messages: List[dict], results: Optional[dict], views: Optional[Dict[str, str]], engine,
                 tools: Optional[list] = None, answer: int = 0, template_kwargs: Optional[dict] = None,
                 memory_room: Optional[int] = None) -> List[dict]:
    """
    `messages` with the stored results of earlier turns in the place of their placeholders. An ID the session does
    not know stays as it is.

    When the prompt and an answer of `answer` tokens do not fit the context, or on a phone the prompt does not fit
    `memory_room` tokens, results shrink to their first line, the oldest first, until a quarter of the room is free:
    then the prompt changes, and is read again, once in many turns. Those of the last two questions come last.
    """
    results, views = results or {}, views if views is not None else {}
    places = []  # where a stored result stands, and its id
    for at, message in enumerate(messages):
        if message.get("role") == "tool" and (found := _PLACEHOLDER.fullmatch(str(message.get("content")).strip())):
            if found[1] in results:
                places.append((at, found[1]))
    if not places:
        return messages
    count = token_counter(engine)
    most = SHORT_ON_PHONES if on_a_phone() else SHORT
    messages = [dict(message) for message in messages]
    for at, call_id in places:
        if call_id not in views:
            text = as_text(results[call_id])
            views[call_id] = _cut(call_id, text, beginning(text, most, count))
        messages[at]["content"] = views[call_id]

    def size() -> int:
        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            return sum(count(str(message.get("content") or "")) for message in messages)
        return count(tokenizer.apply_chat_template(
            messages, tools=tools or None, chat_template=getattr(engine, "chat_template", None),
            add_generation_prompt=True, tokenize=False, **(template_kwargs or {})))

    rooms = []  # what the prompt must fit, and what it shrinks to when it does not
    context = getattr(engine, "context_length", None)
    if context:
        rooms.append((context - (answer if answer > 0 else min(ANSWER, context // 4)), context * 3 // 4))
    if memory_room and on_a_phone():
        rooms.append((memory_room, memory_room * 3 // 4))
    used = size() if rooms else 0
    if all(used <= room for room, _ in rooms):
        return messages
    goal = min(target for _, target in rooms)
    asked = [at for at, message in enumerate(messages) if message.get("role") == "user"]
    recent = asked[-3] if len(asked) > 2 else 0  # the question being asked, and the two before it
    for at, call_id in sorted(places, key=lambda place: (place[0] > recent, place[0])):
        if used <= goal:
            break
        text = as_text(results[call_id])
        shown = _cut(call_id, text, beginning(text.strip().split("\n")[0], FIRST_LINE, count))
        if len(shown) < len(views[call_id]):
            views[call_id] = messages[at]["content"] = shown
            used = size()
    return messages
