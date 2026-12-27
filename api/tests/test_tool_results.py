"""
What later prompts show of a stored tool result (SPEC S1.6): a short one as it was, a long one with its beginning,
and less of the oldest when the room gets tight. One token is one word here.

What this cannot see: whether a model then answers from the result.
"""
import json
from types import SimpleNamespace

import pytest

from api.src.main.harness import ChatHistory, results
from api.src.main.harness.results import beginning, show_results
from api.src.main.settings import SessionKVCache

from .test_harness_prompts import QWEN, call, client_history, over_websocket, served  # noqa: F401


class Words:
    def __call__(self, text, add_special_tokens=True):
        return dict(input_ids=text.split())

    def apply_chat_template(self, messages, tools=None, **kwargs):
        return " ".join(m["content"] for m in messages) + " tool" * len(tools or ())


def engine(context=None):
    return SimpleNamespace(tokenizer=Words(), context_length=context)


def talk(*ids):
    """ One question and one call for each id, and a last question. """
    messages = []
    for one in ids:
        messages += [dict(role="user", content="q"), dict(role="assistant", content="", tool_calls=[dict(id=one)]),
                     dict(role="tool", tool_call_id=one, content=f"<cached_result:{one}>"), dict(role="assistant", content="a")]
    return [*messages, dict(role="user", content="last")]


def shown(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def lines(count, each=10):
    return "\n".join(" ".join([f"l{n}"] + ["w"] * (each - 1)) for n in range(count))


def test_a_short_result_stands_as_it_was():
    messages, short = talk("a", "b"), lines(100)
    got = show_results(messages, dict(a=short, b=dict(t=1)), {}, engine())
    assert shown(got) == [short, '{"t": 1}']
    assert shown(messages) == ["<cached_result:a>", "<cached_result:b>"]  # the history is not changed


def test_an_unknown_id_and_text_that_only_looks_like_one_stay():
    messages = talk("gone") + [dict(role="user", content="<cached_result:a>")]
    assert show_results(messages, dict(a="secret"), {}, engine()) == messages


def test_a_long_result_shows_whole_lines_of_its_beginning():
    text = lines(300)
    [got] = shown(show_results(talk("a"), dict(a=text), {}, engine()))
    kept, note = got.rsplit("\n", 1)
    assert text.startswith(kept + "\n") and len(kept.split()) == 1020
    assert "get_cache_data" in note and "<cached_result:a>" in note


def test_a_phone_keeps_less(monkeypatch):
    monkeypatch.setattr(results.sys, "platform", "android")
    [got] = shown(show_results(talk("a"), dict(a=lines(60)), {}, engine()))
    assert len(got.rsplit("\n", 1)[0].split()) == 510


def test_a_text_without_spaces_is_cut_too():
    text = "가나다라마바사" * 1000
    assert beginning(text, 500, len) == text[:500]


def test_tokens_count_and_not_characters():
    count = lambda text: len(text.encode())
    assert len(beginning("a" * 5000, 900, count)) == 3 * len(beginning("가" * 5000, 900, count))


def test_the_oldest_shrink_once_until_a_quarter_is_free():
    stored, views, tight = {one: lines(40) for one in "abcdef"}, {}, engine(context=2600)
    got = shown(show_results(talk(*"abcdef"), stored, views, tight, answer=300))
    small = [len(text.split()) < 60 for text in got]
    # 2,400 tokens do not fit 2,300. Two go, and 1,950 is the goal.
    assert small == [True, True, False, False, False, False]
    assert got[0].startswith("l0 w w") and "<cached_result:a>" in got[0]
    # A turn later there is room for the new one, so nothing that was sent changes.
    stored["g"] = lines(20)
    again = shown(show_results(talk(*"abcdefg"), stored, views, tight, answer=300))
    assert again[:6] == got and again[6] == lines(20)


def test_a_shrunk_result_stays_shrunk():
    stored, views = {one: lines(40) for one in "abc"}, {}
    first = shown(show_results(talk(*"abc"), stored, views, engine(context=1400), answer=300))
    assert shown(show_results(talk(*"abc"), stored, views, engine(), answer=300)) == first


def test_the_last_two_questions_results_go_last():
    stored = dict(a=lines(5), b=lines(90), c=lines(90))
    got = shown(show_results(talk(*"abc"), stored, {}, engine(context=1500), answer=100))
    assert [len(text.split()) < 60 for text in got] == [True, True, False]


def test_nothing_is_dropped_when_even_that_is_too_long():
    """ The engine then says that the talk is too long (S1.12). """
    messages = talk("a")
    messages[0]["content"] = lines(100)
    got = show_results(messages, dict(a=lines(40)), {}, engine(context=500))
    assert [m["role"] for m in got] == [m["role"] for m in messages] and got[0] == messages[0]


def test_the_sessions_memory_counts_on_a_phone_only(monkeypatch):
    stored = {one: lines(40) for one in "abc"}
    ask = lambda: [len(t.split()) < 60 for t in shown(show_results(talk(*"abc"), stored, {}, engine(), memory_room=1000))]
    assert ask() == [False, False, False]
    monkeypatch.setattr(results.sys, "platform", "ios")
    assert ask() == [True, True, False]


def test_the_room_of_a_sessions_memory(monkeypatch):
    monkeypatch.setenv("GEMSTONE_MAX_SESSION_KV_MEMORY", "1000")
    kv = SessionKVCache()
    assert kv.room is None
    kv.past_key_values, kv.memory_bytes = SimpleNamespace(get_seq_length=lambda: 10), 100
    assert kv.room == 100


@pytest.mark.parametrize("result", ["plain", "with an \ud83d emoji half", 'a "quote" and 한글'])
def test_the_next_turn_begins_with_what_the_model_read(served, result, monkeypatch):  # noqa: F811
    """ So the KV cache goes on past the result. The app sends its history with the placeholder. """
    from api.src.main.harness.tools import FunctionCalling
    monkeypatch.setitem(FunctionCalling.DEFAULT.implementations, "calculate", lambda expression: result)
    client, _, given, script = served
    session = client.post(f"/api/models/{QWEN}/sessions/").json()["session_id"]
    history = []
    script[:] = [call("calculate", expression="1"), ["Done"]]
    client_history(history, "One", over_websocket(client, session, history, "One"))
    assert "<cached_result:" in json.dumps(history)
    script[:] = [["Yes"]]
    over_websocket(client, session, history, "Two")
    before, after = given[-2]["messages"], given[-1]["messages"]
    tool = [m for m in before if m["role"] == "tool"]
    assert len(tool) == 1 and tool == [m for m in after if m["role"] == "tool"]
