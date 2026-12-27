"""
What the chat gives the engine, call by call, compared with a record (SPEC S1.4, S1.6).

The talks go in through the doors a client uses: the WebSocket and the in-app chat for Gemstone's own
harness, and the OpenAI and Ollama routes, which get no prompt and no tool of ours. So the record holds
whatever file the code sits in. It was made before the harness was split from serving; make it again with
`GEMSTONE_RECORD_PROMPTS=1` only when a prompt is meant to change, and read the difference.

What this cannot see: how a model answers.
"""
import copy
import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.src.main import inapp, server
from api.src.main import registry as registry_module
from api.src.main.registry import Registry
from api.tests.test_ollama_api import QWEN, SMOL, FakeEngine, FakeStore

RECORD = Path(__file__).with_name("harness_prompts.json")


def call(name, **arguments):
    return ["<tool_call>", json.dumps(dict(name=name, arguments=arguments)), "</tool_call>"]


# Each talk: the model, and for each message what the user says and what the model answers, reply by reply.
TALKS = {
    "plain": (QWEN, [("Hi", [["Hello"]]), ("And then?", [["<think>", "Hm.", "</think>", "Bye"]])]),
    "without thinking": (QWEN, [("Hi /no_think", [["Hello"]]), ("Again /think", [["Yes"]])]),
    "a tool, and its result again": (QWEN, [
        ("6 times 7?", [call("calculate", expression="6*7"), ["42"]]),
        ("And before?", ["cached", ["Still 42"]]),
    ]),
    "two rounds, two calls at once": (QWEN, [
        ("Both", [call("calculate", expression="1+1") + call("calculate", expression="2+2"),
                  call("calculate", expression="3+3"), ["2, 4, 6"]]),
    ]),
    "calls that cannot be run": (QWEN, [
        ("Try", [["<tool_call>", "not json", "</tool_call>"], call("no_such_tool"), ["Sorry"]]),
    ]),
    "a model without a harness of its own": (SMOL, [("Hi", [["Hello"]]), ("More", [["Yes"]])]),
}


class Scripted(FakeEngine):
    """ Answers with the script and keeps a copy of what it was given. """
    script: list
    given: list

    def __call__(self, messages, tools=None, **kwargs):
        kept = {k: v for k, v in kwargs.items() if k not in ("cancel", "session_kv", "settled", "prefix_owner")}
        self.given.append(copy.deepcopy(dict(messages=messages, tools=tools, session_kv=kwargs.get("session_kv") is not None, **kept)))
        reply = self.script.pop(0)
        if reply == "cached":
            [earlier] = re.findall(r"<cached_result:([^>]+)>", json.dumps(messages))[-1:]
            reply = call("get_cache_data", tool_call_cache_id=earlier)
        yield from reply


def steady(value):
    """ Without the time and the ids, which differ in every run. """
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=repr)
    text = re.sub(r"The user's local time is [^\"]*?\)\. ", "<time>", text)
    for at, one in enumerate(dict.fromkeys(re.findall(r"call_\d{14}_[0-9a-f]{8}", text)), 1):
        text = text.replace(one, f"call_{at}")
    return json.loads(text)


def in_order(messages):
    """ Two calls at once end in any order, so the results of one round are put in order. """
    out, round_ = [], []
    for message in [*messages, None]:
        if message is not None and message.get("role") == "tool":
            round_.append(message)
            continue
        out += sorted(round_, key=lambda m: m["content"])
        round_ = []
        if message is not None:
            out.append(message)
    return out


def seen_by_the_client(frames):
    parts = [json.loads(part) for part in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", frames, re.S)]
    for part in parts:
        if "history" in part:  # its tool messages hold ids only, whose order is that of the calls
            calls = [c["id"] for c in part["history"][0]["tool_calls"]]
            part["history"][1:] = sorted(part["history"][1:], key=lambda m: calls.index(m["tool_call_id"]))
    kinds = dict(call=0, result=1, history=2)
    order = [c["id"] for part in parts if "history" in part for c in part["history"][0]["tool_calls"]]
    parts.sort(key=lambda p: (kinds[next(iter(p))], order.index(p[next(iter(p))]["id"]) if "history" not in p else 0))
    return dict(text=re.sub(r"\n?<tool_call>\n.*?\n</tool_call>", "", frames, flags=re.S), tools=parts)


def client_history(history, said, frames):
    """ As the app keeps it: the tools' messages come in `history` frames, the text around them is the answer. """
    history.append(dict(role="user", content=said))
    for part in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", frames, re.S):
        history.extend(json.loads(part).get("history", []))
    answer = re.sub(r"\s*<tool_call>\n.*?\n</tool_call>", "", frames, flags=re.S)
    history.append(dict(role="assistant", content=re.sub(r"<think>.*?</think>", "", answer, flags=re.S)))


@pytest.fixture
def served(monkeypatch):
    given, script = [], []

    def loader(hf_id):
        engine = Scripted(hf_id, [])
        engine.given, engine.script = given, script
        return engine

    reg = Registry(loader=loader, store=FakeStore(QWEN, SMOL))
    monkeypatch.setattr(registry_module, "registry", reg)
    with TestClient(server.app) as client:
        yield client, reg, given, script
    inapp.reset()
    reg.unload()


def over_websocket(client, session, history, said):
    with client.websocket_connect("/api/chat/streaming") as ws:
        for text in (json.dumps({"session_id": session}), json.dumps(history), said):
            ws.send_text(text)
        frames = []
        while (frame := ws.receive_text()) != "<EOS>":
            frames.append(frame)
    return "".join(frames)


def talk(served, name, door):
    client, reg, given, script = served
    model, turns = TALKS[name]
    session = client.post(f"/api/models/{model}/sessions/").json()["session_id"]
    history, frames = [], []
    for said, replies in turns:
        script[:] = replies
        text = (over_websocket(client, session, history, said) if door == "websocket"
                else "".join(list(inapp.chat(model, copy.deepcopy(history), said, registry=reg))[:-1]))
        assert not script, "the model was asked less often than the script says"
        frames.append(seen_by_the_client(text))
        client_history(history, said, text)
    for one in given:
        one["messages"] = in_order(one["messages"])
    return steady(dict(frames=frames, engine=given))


MESSAGES = [
    dict(role="system", content="Be brief."), dict(role="user", content="Weather?"),
    dict(role="assistant", content="", tool_calls=[dict(id="a", type="function", function=dict(name="w", arguments="{}"))]),
    dict(role="tool", tool_call_id="a", content="sunny " * 2000), dict(role="user", content="So?"),
]
TOOLS = [dict(type="function", function=dict(name="w", description="W", parameters=dict(type="object", properties={})))]


def route(served, door):
    client, _, given, script = served
    script[:] = [["Sunny"]]
    path = "/v1/chat/completions" if door == "openai" else "/api/chat"
    answer = client.post(path, json=dict(model="qwen3:0.6b", stream=False, messages=MESSAGES, tools=TOOLS))
    assert answer.status_code == 200, answer.text
    return steady(dict(engine=given))


CASES = [(door, name) for door in ("websocket", "in the app") for name in TALKS] + [("openai", None), ("ollama", None)]


@pytest.mark.parametrize("door, name", CASES, ids=lambda v: str(v or "messages").replace(" ", "-"))
def test_the_engine_is_given_what_the_record_says(served, door, name):
    result = talk(served, name, door) if name else route(served, door)
    key = f"{door}: {name}" if name else door
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    if os.environ.get("GEMSTONE_RECORD_PROMPTS") == "1":
        RECORD.write_text(json.dumps({**record, key: result}, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        return
    assert result == record[key]
