"""
Gemma 4 marks its thoughts and calls with special tokens, which decoding drops (SPEC S1.10). A small tokenizer with the
same marks stands in for the real one.

What this cannot see: whether the model calls the tools well.
"""
import logging
import threading

import pytest

from api.src.main.engine import _LockedTokenizer, _ReplyText
from api.src.main.reply_marks import QUOTE, ReplyMarks
from api.src.main.tool_calls import read_call

from .test_openai_api import client, fake  # noqa: F401

MARKS = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", QUOTE]


class Tokenizer:
    """ Ids 0 to 4 are the marks, 5 is the end of a turn, and the others are characters. """
    added_tokens_encoder = {**{mark: i for i, mark in enumerate(MARKS)}, "<turn|>": 5}

    def ids(self, text):
        out = []
        while text:
            special = next((t for t in self.added_tokens_encoder if text.startswith(t)), None)
            out.append(self.added_tokens_encoder[special] if special else ord(text[0]))
            text = text[len(special or text[0]):]
        return out

    def decode(self, tokens, skip_special_tokens=False):
        tokens = [tokens] if isinstance(tokens, int) else tokens
        names = {i: t for t, i in self.added_tokens_encoder.items()}
        return "".join(("" if skip_special_tokens else names[t]) if t in names else chr(t) for t in tokens)


REPLY = f"<|channel>thought\nI run it.\n<channel|>One moment.<|tool_call>call:Bash{{command:{QUOTE}echo hi{QUOTE},timeout:5}}<tool_call|><turn|>"
TEXT = f"<think>\nI run it.\n</think>One moment.<tool_call>call:Bash{{command:{QUOTE}echo hi{QUOTE},timeout:5}}</tool_call>"


def test_the_marks_come_out_as_the_tags_gemstone_reads():
    tokenizer = _LockedTokenizer(Tokenizer(), threading.Lock())
    assert tokenizer.decode(tokenizer.ids(REPLY), skip_special_tokens=True) == TEXT
    assert tokenizer.decode(tokenizer.ids(REPLY)) == REPLY


def test_a_reply_that_arrives_token_by_token_never_takes_text_back():
    tokenizer, given = _LockedTokenizer(Tokenizer(), threading.Lock()), ""
    reply, tokens = _ReplyText(tokenizer), tokenizer.ids(REPLY)
    for n in range(1, len(tokens) + 1):
        given += "".join(reply.more(tokens[:n], done=n == len(tokens)))
        assert TEXT.startswith(given)
    assert given == TEXT


LINES = f"<|channel>thought\nOne.\n\nTwo.\n<channel|>- a\n- b\n<|tool_call>call:Write{{text:{QUOTE}x\n\n  y\n{QUOTE}}}<tool_call|><turn|>"
LINES_TEXT = f"<think>\nOne.\n\nTwo.\n</think>- a\n- b\n<tool_call>call:Write{{text:{QUOTE}x\n\n  y\n{QUOTE}}}</tool_call>"


def test_one_token_alone():
    """ transformers 5.27's streamer asks for the last token by its number after every line. """
    tokenizer = _LockedTokenizer(Tokenizer(), threading.Lock())
    assert [tokenizer.decode(token, skip_special_tokens=True) for token in (10, 2, 5)] == ["\n", "<tool_call>", ""]


@pytest.mark.parametrize("reply, text", [(REPLY, TEXT), (LINES, LINES_TEXT)])
def test_the_streamer_of_transformers_gives_the_same(reply, text):
    streamers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    tokenizer = _LockedTokenizer(Tokenizer(), threading.Lock())
    streamer = streamers.TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    streamer.put(torch.tensor([[65]]))
    for token in tokenizer.ids(reply):
        streamer.put(torch.tensor([token]))
    streamer.end()
    assert "".join(streamer) == text


def test_another_tokenizer_is_left_alone():
    class Other(Tokenizer):
        added_tokens_encoder = {"<|tool_call>": 2, "<turn|>": 5}

    tokenizer = _LockedTokenizer(Other(), threading.Lock())
    assert tokenizer.decode([2, 65, 5], skip_special_tokens=True) == "A"
    assert not tokenizer.marks.thinks_already([0])


def test_a_prompt_that_ends_inside_a_thought():
    """ After a tool's result Gemma 4's prompt opens the thought itself, so the reply starts in it. """
    tokenizer = Tokenizer()
    marks = ReplyMarks(tokenizer)
    assert marks.thinks_already(tokenizer.ids("<|channel>a<channel|>b<|channel>thought\n"))
    assert not marks.thinks_already(tokenizer.ids("<|channel>a<channel|>b"))
    assert not marks.thinks_already(tokenizer.ids("hello"))


def test_a_call_of_gemma_4():
    q = QUOTE
    assert read_call(f"call:Edit{{all:true,count:3,rate:0.5,nothing:null,old:{q}a, b: {{\"c\"}}\n  d{q}}}") == (
        "Edit", dict(all=True, count=3, rate=0.5, nothing=None, old='a, b: {"c"}\n  d'))
    assert read_call(f"call:mcp__a-b__c{{items:[{{x:{q}1{q},y:[]}},{q}z{q}],more:{{}}}}") == (
        "mcp__a-b__c", dict(items=[dict(x="1", y=[]), "z"], more={}))
    assert read_call("call:now{}") == ("now", {})


def test_small_slips_of_a_call_of_gemma_4():
    assert read_call(f'call:a{{ x : "say \\"hi\\"" , {QUOTE}y{QUOTE}: Asia/Seoul }}') == ("a", dict(x='say "hi"', y="Asia/Seoul"))


@pytest.mark.parametrize("bad", ["call:a", "call:a{x}", "call:a{x:1", f"call:a{{x:{QUOTE}1}}", "call:a{x:1}}", "call:a{x:[1,]}", "call:{}"])
def test_what_is_no_call_of_gemma_4(bad):
    assert read_call(bad) is None


def test_the_routes_hand_a_call_of_gemma_4_on(client, fake):  # noqa: F811
    fake.chunks = [TEXT[i:i + 7] for i in range(0, len(TEXT), 7)]
    tools = [dict(type="function", function=dict(name="Bash", parameters=dict(type="object", properties={})))]
    talk = [dict(role="user", content="Hi")]
    body = dict(model="qwen3", messages=talk, tools=tools, stream=False)
    message = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"] == dict(name="Bash", arguments='{"command": "echo hi", "timeout": 5}')
    assert message["content"] == "One moment." and message["reasoning_content"] == "I run it."
    message = client.post("/api/chat", json=body).json()["message"]
    assert message["tool_calls"] == [dict(function=dict(name="Bash", arguments=dict(command="echo hi", timeout=5)))]
    content = client.post("/v1/messages", json=dict(
        model="qwen3", max_tokens=100, messages=talk, tools=[dict(name="Bash", input_schema=dict(type="object"))])).json()["content"]
    assert [block["type"] for block in content] == ["thinking", "text", "tool_use"]
    assert (content[2]["name"], content[2]["input"]) == ("Bash", dict(command="echo hi", timeout=5))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/api/chat"])
def test_a_failed_reply_leaves_its_cause_in_the_log(client, fake, path, stream, monkeypatch):  # noqa: F811
    """ The client gets one sentence; without the log nobody could say where an error 500 came from (SPEC S1.10). """
    def fails(self, *args, **kwargs):
        raise KeyError("lost")
        yield

    monkeypatch.setattr(type(fake), "__call__", fails)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    monkeypatch.setattr(logging.getLogger("gemstone.api"), "handlers", [handler])
    response = client.post(path, json=dict(model="qwen3", max_tokens=10, stream=stream, messages=[dict(role="user", content="Hi")]))
    assert "lost" in response.text
    [record] = records
    assert record.exc_info[0] is KeyError
