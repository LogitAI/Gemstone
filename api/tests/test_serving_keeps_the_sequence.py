"""
Serving never changes a sequence it was given (SPEC S1.6, S1.10, S1.15; INTENT 4.1): what the model reads is the
template over exactly the messages and tools of the request, and what does not fit is an error, never a silent cut.

The requests go through the public routes to the real `Engine.__call__`; only the generation behind it is a stand-in.
The template here writes every field of every message, so a lost or added one shows. What this cannot see: what a
model's own template leaves out.
"""
import json

import pytest
from fastapi.testclient import TestClient

from api.src.main import registry as registry_module
from api.src.main import server
from api.src.main.engine import Engine, PromptTooLong
from api.src.main.harness import ChatHistory, Harness
from api.src.main.models.base import BaseModel
from api.src.main.registry import Registry
from api.tests.test_ollama_api import QWEN, FakeStore
from api.tests.test_queue_budget import make_engine

CONTEXT = 12000
MODEL = "qwen3:0.6b"


class Words:
    """ One token for each word, and a template that hides nothing. """

    def apply_chat_template(self, messages, tools=None, chat_template=None, add_generation_prompt=True, tokenize=False, **more):
        return json.dumps(dict(messages=messages, tools=tools, **more), sort_keys=True, ensure_ascii=False)

    def __call__(self, text, add_special_tokens=False, **_):
        return {"input_ids": text.split()}

    def encode(self, text, add_special_tokens=False):
        return text.split()


@pytest.fixture
def served(monkeypatch):
    engine = make_engine(prompt_length=0, context=CONTEXT)
    engine.tokenizer = Words()
    engine.read = []  # the prompts whose generation started

    def generate(input_ids, max_new_tokens, *args):
        engine.read.append((" ".join(input_ids), max_new_tokens))
        yield from engine.answer

    engine._generate_exclusive = generate
    engine._batcher = None
    engine.answer = ["Sunny"]
    reg = Registry(loader=lambda hf_id: engine, store=FakeStore(QWEN), close=lambda engine: None)
    monkeypatch.setattr(registry_module, "registry", reg)
    with TestClient(server.app) as client:
        yield client, engine
    reg.unload()


def template(messages, tools=None, **more):
    return Words().apply_chat_template(messages, tools=tools, **more)


TOOLS = [dict(type="function", function=dict(name="w", description="Weather", parameters=dict(type="object")))]
LONG = " ".join(["sunny"] * 5000)


def test_openai_the_prompt_is_the_template_over_the_messages(served):
    client, engine = served
    call = dict(id="a", type="function", function=dict(name="w", arguments='{"city": "Seoul"}'))
    r = client.post("/v1/chat/completions", json=dict(model=MODEL, tools=TOOLS, messages=[
        dict(role="system", content="Be brief."), dict(role="user", content=[dict(type="text", text="Weather?")]),
        dict(role="assistant", content=None, reasoning_content="Ask the tool.", tool_calls=[call]),
        dict(role="tool", tool_call_id="a", content=LONG), dict(role="user", content="So?"),
    ]))

    assert r.status_code == 200, r.text
    [(prompt, _)] = engine.read
    assert prompt == template([
        dict(role="system", content="Be brief."), dict(role="user", content="Weather?"),
        dict(role="assistant", content="", reasoning_content="Ask the tool.",
             tool_calls=[dict(id="a", type="function", function=dict(name="w", arguments=dict(city="Seoul")))]),
        dict(role="tool", content=LONG, tool_call_id="a"), dict(role="user", content="So?"),
    ], TOOLS)


def test_ollama_the_prompt_is_the_template_over_the_messages(served):
    client, engine = served
    call = dict(function=dict(name="w", arguments=dict(city="Seoul")))
    r = client.post("/api/chat", json=dict(model=MODEL, stream=False, think=True, tools=TOOLS, messages=[
        dict(role="system", content="Be brief."), dict(role="user", content="Weather?"),
        dict(role="assistant", content="", thinking="Ask the tool.", tool_calls=[call]),
        dict(role="tool", tool_name="w", content=LONG), dict(role="user", content="So?"),
    ]))

    assert r.status_code == 200, r.text
    [(prompt, _)] = engine.read
    assert prompt == template([
        dict(role="system", content="Be brief."), dict(role="user", content="Weather?"),
        dict(role="assistant", content="", reasoning_content="Ask the tool.", tool_calls=[call]),
        dict(role="tool", content=LONG, name="w"), dict(role="user", content="So?"),
    ], TOOLS, enable_thinking=True)


TOO_LONG = " ".join(["word"] * (CONTEXT + 1))


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("limit", [None, 16])
def test_openai_too_long_is_a_400_before_anything_is_generated(served, stream, limit):
    client, engine = served
    body = dict(model=MODEL, stream=stream, messages=[dict(role="user", content=TOO_LONG)])
    r = client.post("/v1/chat/completions", json=body if limit is None else dict(body, max_tokens=limit))

    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded" and str(CONTEXT) in r.json()["error"]["message"]
    assert engine.read == []


@pytest.mark.parametrize("path, prompt", [
    ("/api/chat", dict(messages=[dict(role="user", content=TOO_LONG)])), ("/api/generate", dict(prompt=TOO_LONG)),
])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("limit", [None, 16])
def test_ollama_too_long_is_a_400_before_anything_is_generated(served, path, prompt, stream, limit):
    client, engine = served
    options = {} if limit is None else dict(options=dict(num_predict=limit))
    r = client.post(path, json=dict(model=MODEL, stream=stream, **prompt, **options))

    assert r.status_code == 400
    assert "context length" in r.json()["error"] and engine.read == []


def test_ollama_drops_the_oldest_messages_only_when_the_client_asks_for_it(served):
    client, engine = served
    half = " ".join(["word"] * (CONTEXT // 2))
    messages = [dict(role="system", content="Be brief."), dict(role="user", content=half),
                dict(role="assistant", content="Yes."), dict(role="user", content=half)]
    body = dict(model=MODEL, stream=False, messages=messages)

    assert client.post("/api/chat", json=body).status_code == 400
    assert client.post("/api/chat", json=dict(body, truncate=False)).status_code == 400
    assert engine.read == []
    assert client.post("/api/chat", json=dict(body, truncate=True)).status_code == 200
    [(prompt, _)] = engine.read
    assert prompt == template([messages[0], *messages[2:]])


def test_ollama_truncate_keeps_the_last_message_so_that_alone_too_long_is_a_400(served):
    client, engine = served
    r = client.post("/api/chat", json=dict(model=MODEL, truncate=True, messages=[
        dict(role="user", content="Hi"), dict(role="user", content=TOO_LONG)]))

    assert r.status_code == 400 and engine.read == []


def test_a_limit_larger_than_the_room_ends_at_the_room_and_says_so(served):
    client, engine = served
    messages = [dict(role="user", content=" ".join(["word"] * (CONTEXT - 20)))]
    room = CONTEXT - len(template(messages).split())
    engine.answer = ["word "] * room

    r = client.post("/v1/chat/completions", json=dict(model=MODEL, messages=messages, max_tokens=500))
    assert r.json()["choices"][0]["finish_reason"] == "length"
    r = client.post("/api/chat", json=dict(model=MODEL, stream=False, messages=messages))
    assert r.json()["done_reason"] == "length"
    assert [limit for _, limit in engine.read] == [room, room]
    engine.answer = ["word"]
    r = client.post("/v1/chat/completions", json=dict(model=MODEL, messages=messages, max_tokens=500))
    assert r.json()["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("path, body", [
    ("/api/chat", dict(messages=[dict(role="user", content="What is this?", images=["aGk="])])),
    ("/api/generate", dict(prompt="What is this?", images=["aGk="])),
    ("/v1/chat/completions", dict(messages=[dict(role="user", content=[
        dict(type="text", text="What is this?"), dict(type="image_url", image_url=dict(url="data:image/png;base64,aGk="))])])),
])
def test_an_image_is_refused_with_the_model_and_the_reason(served, path, body):
    client, engine = served
    r = client.post(path, json=dict(model=MODEL, **body))

    error = r.json()["error"]
    message = error if isinstance(error, str) else error["message"]
    assert r.status_code == 400 and MODEL in message and "text only" in message
    assert engine.read == []


def test_the_chat_says_that_it_is_too_long_and_what_to_do():
    class Plain(BaseModel):
        model_id = "test"

    def engine(messages, **kwargs):
        raise PromptTooLong(41000, 40960)
        yield

    text = "".join(Harness(Plain(engine=engine)).chat(ChatHistory(), "Hi"))
    assert "ERROR:" in text and "41000" in text and "new chat" in text


def test_the_engine_checks_the_length_with_a_limit_too():
    engine = make_engine(prompt_length=100, context=100)
    assert isinstance(engine, Engine)
    for limit in (0, 1, 5000):
        with pytest.raises(PromptTooLong) as raised:
            list(engine([dict(role="user", content="hi")], max_new_tokens=limit))
        assert (raised.value.prompt_tokens, raised.value.context_length) == (100, 100)
