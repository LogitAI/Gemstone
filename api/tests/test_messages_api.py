"""
The Anthropic-compatible route (SPEC S1.19): what a request becomes for the model, and what its output becomes for the
client. A scripted engine stands in for the model.

What this cannot see: whether a model calls the tools well.
"""
import json
import threading
import time

import pytest

from api.src.main import messages_api
from api.src.main.engine import PromptTooLong
from api.src.main.tool_calls import read_call

from .test_openai_api import TOOL_CALL_CHUNKS, client, fake  # noqa: F401

TOOL = dict(name="get_weather", description="Weather for a city", input_schema=dict(
    type="object", properties=dict(city=dict(type="string"), days=dict(type="integer")), required=["city"]))


def ask(client, **body):  # noqa: F811
    headers = body.pop("headers", None)
    body = {"model": "qwen3", "max_tokens": 100, "messages": [dict(role="user", content="Hi")], **body}
    return client.post("/v1/messages?beta=true", json=body, headers=headers)


def events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for part in response.text.strip().split("\n\n"):
        name, data = part.split("\n")
        data = json.loads(data.removeprefix("data: "))
        assert name == f"event: {data['type']}"
        out.append(data)
    return out


def test_a_reply(client, fake):  # noqa: F811
    r = ask(client, system="Be kind.", temperature=0.5, top_p=0.9, top_k=5).json()
    assert r["type"] == "message" and r["role"] == "assistant" and r["model"] == "qwen3" and r["id"].startswith("msg_")
    assert r["content"] == [dict(type="text", text="Hello there!")]
    assert (r["stop_reason"], r["stop_sequence"]) == ("end_turn", None)
    assert r["usage"]["input_tokens"] > 0 and r["usage"]["output_tokens"] > 0
    [call] = fake.calls
    assert call["messages"] == [dict(role="system", content="Be kind."), dict(role="user", content="Hi")]
    assert call["tools"] is None and "chat_template_kwargs" not in call
    assert (call["max_new_tokens"], call["temperature"], call["top_p"], call["top_k"]) == (100, 0.5, 0.9, 5)


def test_a_whole_talk_with_tools_keeps_its_order(client, fake):  # noqa: F811
    ask(client, system=[dict(type="text", text="A", cache_control=dict(type="ephemeral")), dict(type="text", text="\nB")], tools=[TOOL], messages=[
        dict(role="user", content=[dict(type="text", text="one"), dict(type="text", text=" two")]),
        dict(role="assistant", content=[
            dict(type="thinking", thinking="Hm.", signature="x"), dict(type="text", text="Let me look."),
            dict(type="tool_use", id="t1", name="get_weather", input=dict(city="Seoul")),
            dict(type="tool_use", id="t2", name="get_weather", input={})]),
        dict(role="user", content=[
            dict(type="tool_result", tool_use_id="t1", content="21C"),
            dict(type="tool_result", tool_use_id="t2", content=[dict(type="text", text="no city")], is_error=True),
            dict(type="text", text="Go on.")]),
        dict(role="system", content="# Environment"),
    ])
    [call] = fake.calls
    function = lambda **arguments: dict(name="get_weather", arguments=arguments)
    assert call["messages"] == [
        dict(role="system", content="A\nB"), dict(role="user", content="one two"),
        dict(role="assistant", content="Let me look.", reasoning_content="Hm.", tool_calls=[
            dict(id="t1", type="function", function=function(city="Seoul")), dict(id="t2", type="function", function=function())]),
        dict(role="tool", tool_call_id="t1", content="21C"), dict(role="tool", tool_call_id="t2", content="no city"),
        dict(role="user", content="Go on."), dict(role="system", content="# Environment")]
    assert call["tools"] == [dict(type="function", function=dict(
        name="get_weather", description="Weather for a city", parameters=TOOL["input_schema"]))]


def test_thinking_and_a_tool_call_come_back_as_blocks(client, fake):  # noqa: F811
    fake.chunks = TOOL_CALL_CHUNKS
    r = ask(client, tools=[TOOL]).json()
    thinking, call = r["content"]
    assert thinking == dict(type="thinking", thinking="The user wants the weather.", signature="")
    assert call.pop("id").startswith("toolu_")
    assert call == dict(type="tool_use", name="get_weather", input=dict(city="Seoul"))
    assert r["stop_reason"] == "tool_use"


def test_the_stream_says_the_same_as_the_reply(client, fake):  # noqa: F811
    fake.chunks = [*TOOL_CALL_CHUNKS[:4], "Look", "ing. ", *TOOL_CALL_CHUNKS[5:], "\n", *TOOL_CALL_CHUNKS[5:]]
    whole = ask(client, tools=[TOOL]).json()
    got = events(ask(client, tools=[TOOL], stream=True))
    assert got[0]["type"] == "message_start" and got[0]["message"]["content"] == []
    assert got[0]["message"]["usage"]["input_tokens"] == whole["usage"]["input_tokens"]
    assert [e["type"] for e in got[-2:]] == ["message_delta", "message_stop"]
    assert got[-2]["delta"] == dict(stop_reason="tool_use", stop_sequence=None)
    assert got[-2]["usage"] == whole["usage"]
    blocks, open_ = [], None
    for e in got[1:-2]:
        if e["type"] == "content_block_start":
            assert open_ is None and e["index"] == len(blocks)
            open_ = e["index"]
            blocks.append(dict(e["content_block"], raw=""))
        elif e["type"] == "content_block_delta":
            assert e["index"] == open_
            delta = dict(e["delta"])
            assert delta.pop("type") in ("text_delta", "thinking_delta", "input_json_delta")
            blocks[-1]["raw"] += next(iter(delta.values()))
        else:
            assert (e["type"], e["index"]) == ("content_block_stop", open_)
            open_ = None
    assert open_ is None and [b["type"] for b in blocks] == ["thinking", "text", "tool_use", "tool_use"]
    for got_, want in zip(blocks, whole["content"]):
        assert (json.loads(got_["raw"]) if want["type"] == "tool_use" else got_["raw"]) == want[
            "input" if want["type"] == "tool_use" else want["type"]]


@pytest.mark.parametrize("thinking, want", [
    (None, None), (dict(type="disabled"), False), (dict(type="enabled", budget_tokens=2000), True), (dict(type="adaptive"), True)])
def test_thinking_switches_the_template(client, fake, thinking, want):  # noqa: F811
    ask(client, **({} if thinking is None else dict(thinking=thinking)))
    assert fake.calls[0].get("chat_template_kwargs") == (None if want is None else dict(enable_thinking=want))


@pytest.mark.parametrize("body", [
    {}, dict(system="Be kind.", thinking=dict(type="disabled")),
    dict(tools=[TOOL], messages=[
        dict(role="user", content="Weather?"), dict(role="assistant", content=[dict(type="tool_use", id="t1", name="get_weather", input=dict(city="Seoul"))]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id="t1", content="21C")])])])
def test_a_count_is_what_the_reply_reports(client, fake, body):  # noqa: F811
    replied = ask(client, **body).json()["usage"]["input_tokens"]
    before = len(fake.calls)
    request = {"model": "qwen3", "messages": [dict(role="user", content="Hi")], **body}
    counted = client.post("/v1/messages/count_tokens?beta=true", json=request)
    assert (counted.status_code, counted.json()) == (200, dict(input_tokens=replied)) and replied > 0
    assert len(fake.calls) == before, "a count generates nothing"


def test_a_count_refuses_and_frees_the_model_and_downloads_nothing(client, fake, monkeypatch):  # noqa: F811
    from api.src.main import registry as registry_module
    count = lambda **body: client.post("/v1/messages/count_tokens", json={"model": "qwen3", "messages": [dict(role="user", content="Hi")], **body})
    image = count(messages=[dict(role="user", content=[dict(type="image", source={})])])
    assert image.status_code == 400 and image.json()["error"]["type"] == "invalid_request_error"
    assert count(model="nobody/nothing").status_code == 404

    fetched = []
    acquire = registry_module.registry.acquire
    monkeypatch.setattr(registry_module.registry, "acquire", lambda hf_id, keep_alive, fetch=False: (fetched.append(fetch), acquire(hf_id, keep_alive, fetch))[1])
    monkeypatch.setattr(messages_api, "count_prompt", lambda *_: 1 / 0)
    assert count().status_code == 500
    assert fetched == [False]
    assert all(r.active == 0 for r in registry_module.registry._residents.values())


def test_why_a_reply_ended(client, fake, monkeypatch):  # noqa: F811
    r = ask(client, stop_sequences=["!", "there"]).json()
    assert (r["stop_reason"], r["stop_sequence"], r["content"][0]["text"]) == ("stop_sequence", "there", "Hello")
    count = ask(client).json()["usage"]["output_tokens"]
    assert ask(client, max_tokens=count).json()["stop_reason"] == "max_tokens"

    def full(self, messages, settled=None, **kwargs):
        settled["max_new_tokens"] = count
        yield from self.chunks
    monkeypatch.setattr(type(fake), "__call__", full)
    assert ask(client, max_tokens=32000).json()["stop_reason"] == "model_context_window_exceeded"


@pytest.mark.parametrize("stream", [False, True])
def test_a_prompt_that_is_too_long_is_told_in_the_words_clients_know(client, fake, monkeypatch, stream):  # noqa: F811
    def refuse(self, *args, **kwargs):
        raise PromptTooLong(50000, 40960)
        yield
    monkeypatch.setattr(type(fake), "__call__", refuse)
    r = ask(client, stream=stream)
    assert r.status_code == 400 and r.json()["type"] == "error"
    assert r.json()["error"] == dict(type="invalid_request_error", message="prompt is too long: 50000 tokens > 40960 maximum")


IMAGE = dict(type="image", source=dict(type="base64", media_type="image/png", data=""))


@pytest.mark.parametrize("body, words", [
    (dict(messages=[dict(role="user", content=[IMAGE])]), ["qwen3", "image", "text only"]),
    (dict(messages=[dict(role="user", content=[dict(type="tool_result", tool_use_id="a", content=[IMAGE])])]), ["qwen3", "image"]),
    (dict(messages=[dict(role="assistant", content=[dict(type="redacted_thinking", data="x")])]), ["redacted_thinking"]),
    (dict(messages=[dict(role="tool", content="x")]), ["messages.0.role"]),
    (dict(messages=[dict(role="user", content=["x"])]), ["str"]),
    (dict(tools=[dict(type="web_search_20250305", name="web_search")]), ["web_search_20250305"]),
    (dict(tools=[TOOL], tool_choice=dict(type="any")), ["tool_choice", "any"]),
    (dict(max_tokens=0), ["max_tokens"]),
    (dict(max_tokens=None), ["max_tokens"]),
])
def test_what_cannot_be_done_is_refused(client, fake, body, words):  # noqa: F811
    r = ask(client, **body)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert all(word in r.json()["error"]["message"] for word in words)
    assert not fake.calls


def test_unknown_model_and_tool_choice_none(client, fake):  # noqa: F811
    r = ask(client, model="no-such-model")
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"
    ask(client, tools=[TOOL], tool_choice=dict(type="none"))
    assert fake.calls[0]["tools"] is None


@pytest.mark.parametrize("error, status, kind", [("ModelUnavailable", 404, "not_found_error"), ("ModelBusy", 503, "overloaded_error")])
def test_a_model_that_cannot_be_had_now(client, fake, monkeypatch, error, status, kind):  # noqa: F811
    from api.src.main import registry

    def refuse(*args):
        raise getattr(registry, error)("the reason", *(["short", True] if error == "ModelUnavailable" else []))
    monkeypatch.setattr(registry.registry, "acquire", refuse)
    r = ask(client)
    assert (r.status_code, r.json()["error"]) == (status, dict(type=kind, message="the reason"))


def test_a_deferred_tool_is_left_out_until_it_is_loaded(client, fake):  # noqa: F811
    tools = [TOOL, dict(TOOL, name="later", defer_loading=True)]
    names = lambda call: [t["function"]["name"] for t in call["tools"]]
    ask(client, tools=tools)
    ask(client, tools=tools, messages=[
        dict(role="assistant", content=[dict(type="tool_use", id="s", name="get_weather", input={})]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id="s", content=[dict(type="tool_reference", tool_name="later")])])])
    assert names(fake.calls[0]) == ["get_weather"] and names(fake.calls[1]) == ["get_weather", "later"]
    assert json.loads(fake.calls[1]["messages"][-1]["content"])["name"] == "later"


def test_a_long_wait_is_filled_with_pings(client, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(messages_api, "PING_EVERY", 0.05)

    def slow(self, *args, **kwargs):
        time.sleep(0.3)
        yield "Hello"
        time.sleep(0.3)
        yield " there"
    monkeypatch.setattr(type(fake), "__call__", slow)
    kinds = [e["type"] for e in events(ask(client, stream=True))]
    assert kinds[0] == "message_start" and kinds.count("ping") >= 4 and kinds[-1] == "message_stop"


def test_an_error_in_the_stream_is_an_event_and_frees_the_model(client, fake, monkeypatch):  # noqa: F811
    from api.src.main import registry
    closed = threading.Event()

    def broken(self, *args, **kwargs):
        try:
            yield "Hello"
            raise RuntimeError("no memory")
        finally:
            closed.set()
    monkeypatch.setattr(type(fake), "__call__", broken)
    last = events(ask(client, stream=True))[-1]
    assert last["type"] == "error" and last["error"]["type"] == "api_error" and "no memory" in last["error"]["message"]
    assert closed.is_set() and registry.registry.unload() != 0


def test_the_key_may_come_in_x_api_key(client, fake, monkeypatch):  # noqa: F811
    monkeypatch.setenv("GEMSTONE_API_KEY", "secret")
    assert ask(client).status_code == 401
    assert ask(client, headers={"x-api-key": "wrong"}).status_code == 401
    assert ask(client, headers={"x-api-key": "secret"}).status_code == 200
    assert ask(client, headers={"Authorization": "Bearer secret"}).status_code == 200
    assert fake.calls[0]["prefix_owner"] == fake.calls[1]["prefix_owner"]


# --- the two forms of a call ----------------------------------------------------------------------

SCHEMA = [dict(type="function", function=dict(name="edit", parameters=dict(type="object", properties=dict(
    path=dict(type="string"), line=dict(type="integer"), all=dict(type="boolean"), tags=dict(type="array"),
    either=dict(anyOf=[dict(type="string"), dict(type="number")]), kind=dict(enum=["1", "2"])))))]


def test_a_call_in_tags_is_read_with_the_tools_schema():
    text = ("\n<function=edit>\n<parameter=path>\n12\n</parameter>\n<parameter=line>\n7\n</parameter>\n<parameter=all>\nTrue\n</parameter>\n"
            "<parameter=tags>\n[\"a\"]\n</parameter>\n<parameter=either>\n3\n</parameter>\n<parameter=kind>1</parameter>\n"
            "<parameter=new>\n  if a < b:\n\n</parameter>\n</function>\n")
    assert read_call(text, SCHEMA) == ("edit", {
        "path": "12", "line": 7, "all": True, "tags": ["a"], "either": "3", "kind": "1", "new": "  if a < b:\n"})
    assert read_call("<function=now>\n</function>") == ("now", {})


def test_a_call_in_json():
    assert read_call('{"name": "a", "arguments": {"x": 1}}') == ("a", {"x": 1})
    assert read_call('{"name": "a", "arguments": "{\\"x\\": 1}"}') == ("a", {"x": 1})
    assert read_call('{"name": "a", "parameters": {"x": 1}}') == ("a", {"x": 1})
    for bad in ("", "x", "[]", "{}", '{"name": 1}', '{"name": "a", "arguments": [1]}', '{"name": "a", "arguments": "x"}'):
        assert read_call(bad) is None


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
def test_the_other_routes_read_tags_too(client, fake, path):  # noqa: F811
    fake.chunks = ["<tool_call>\n<function=edit>\n<parameter=line>\n7\n", "</parameter>\n</function>\n</tool_call>"]
    r = client.post(path, json=dict(model="qwen3", stream=False, tools=SCHEMA, messages=[dict(role="user", content="x")])).json()
    message = r["choices"][0]["message"] if "choices" in r else r["message"]
    arguments = message["tool_calls"][0]["function"]["arguments"]
    assert (json.loads(arguments) if isinstance(arguments, str) else arguments) == dict(line=7)
