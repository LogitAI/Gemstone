"""
A request that finds the model free runs alone, which is faster, and goes on in the batch when a second one
comes (SPEC S1.12). Nothing that was sent changes, and the second one does not wait for the first one's reply.

Small float32 models with random weights, uncompiled: here both ways give the same tokens. Quantised ones need not.
"""
import threading

import pytest

from api.src.main import engine as engine_module, prefix_cache

from .conftest import capability_skip_reason
from .test_gemma4_assistant import make_target
from .test_prefix_cache import PART, small_llama, words

REQUESTS = {"greedy": dict(temperature=0.0), "seeded": dict(temperature=0.9, top_k=30, top_p=0.95, seed=7)}
LENGTH = 40


@pytest.fixture(params=["llama", "gemma4"])
def small(request, tmp_path, monkeypatch):
    reason = capability_skip_reason("gemma4") if request.param == "gemma4" else None
    if reason:
        pytest.skip(reason)
    import torch

    monkeypatch.setattr(prefix_cache, "PART", PART)
    monkeypatch.setattr(engine_module, "PART", PART)
    folder = (small_llama if request.param == "llama" else make_target)(tmp_path / "model")
    small = engine_module.Engine(folder, dtype=torch.float32, compiled=False, kv_cache_tokens=512,
                                 chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    if not small.batching:
        pytest.skip(small.batching_unavailable)
    small.joined = []
    add = small._batcher.manager.add_request

    def add_request(**request):
        small.joined.append(request)
        return add(**request)

    monkeypatch.setattr(small._batcher.manager, "add_request", add_request)
    yield small
    small.close()


def ask(engine, text, **more):
    return engine([dict(role="user", content=text)], **{"max_new_tokens": LENGTH, "prefix_owner": "a", **more})


def batched(engine, text, monkeypatch, **more):
    with monkeypatch.context() as patch:
        patch.setattr(engine, "alone_first", False)
        return "".join(ask(engine, text, **more))


def meets(engine, text, other, when, **request):
    """
    The chunks of a request and the text of one that comes at the `when`-th call of the model. Whichever enters the
    batch first waits there for the other, which never comes if it waits for the whole reply.
    """
    calls, second, both, errors = [], [], threading.Event(), []
    add = engine._batcher.manager.add_request

    def add_request(**given):
        engine_waits = len(engine.joined) == 0
        result = add(**given)
        if engine_waits:
            assert both.wait(20), "the second request waits for the first one's reply"
        both.set() if len(engine.joined) == 2 else None
        return result

    def comes():
        try:
            second.append("".join(ask(engine, other, temperature=0.0, max_new_tokens=6)))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=comes)

    def call(*_):
        calls.append(1)
        if len(calls) == when:
            thread.start()
            while not engine._gate._shared_waiting:
                assert thread.is_alive()
                threading.Event().wait(0.002)

    engine.joined.clear()
    hook = engine.model.register_forward_hook(call)
    engine._batcher.manager.add_request = add_request
    try:
        chunks = list(ask(engine, text, **request))
        thread.join(60)
    finally:
        engine._batcher.manager.add_request = add
        hook.remove()
    assert not errors and second, errors
    assert not (engine._gate._shared or engine._gate._exclusive)
    return chunks, second[0]


@pytest.mark.parametrize("kind", REQUESTS)
def test_one_request_never_meets_the_batch(small, kind, monkeypatch):
    text = words(small, 60, 1)
    alone = "".join(ask(small, text, **REQUESTS[kind]))
    assert alone and small.joined == []
    assert batched(small, text, monkeypatch, **REQUESTS[kind]) == alone and len(small.joined) == 1


@pytest.mark.parametrize("kept", [True, False], ids=["prompts kept", "none kept"])
@pytest.mark.parametrize("kind", REQUESTS)
def test_a_second_one_during_the_prompt(small, kind, kept, monkeypatch):
    text, other = words(small, 100, 1), words(small, 9, 2)
    owner = "a" if kept else None
    want, short = "".join(ask(small, text, **REQUESTS[kind])), batched(small, other, monkeypatch, temperature=0.0, max_new_tokens=6)
    small._prefixes.clear()

    chunks, second = meets(small, text, other, 2, prefix_owner=owner, **REQUESTS[kind])

    assert ("".join(chunks), second) == (want, short)
    assert max(joined["max_new_tokens"] for joined in small.joined) == LENGTH  # it had no token yet, and two of about six parts were read
    window = getattr(small.model.config.get_text_config(), "sliding_window", None)  # drops what a cut would need
    assert (small._prefixes.memory_bytes > 0) == (kept and not window)


@pytest.mark.parametrize("kind", REQUESTS)
def test_a_second_one_in_the_middle_of_the_answer(small, kind, monkeypatch):
    text, other = words(small, 10, 1), words(small, 9, 2)
    want, short = "".join(ask(small, text, **REQUESTS[kind])), batched(small, other, monkeypatch, temperature=0.0, max_new_tokens=6)

    chunks, second = meets(small, text, other, 12, **REQUESTS[kind])

    assert ("".join(chunks), second) == (want, short)
    assert max(joined["max_new_tokens"] for joined in small.joined) == LENGTH - 12


def test_what_was_sent_stays_when_the_batch_would_say_something_else(small, monkeypatch):
    """ As quantised models do: the batch's part begins after the tokens that were sent, and only adds to them. """
    text, other = words(small, 10, 1), words(small, 9, 2)
    want = "".join(ask(small, text, **REQUESTS["greedy"]))
    kept = "".join(ask(small, text, **REQUESTS["greedy"], max_new_tokens=12))
    start, original = small._batcher.start, small.model.get_output_embeddings().weight.detach().clone()

    def other_numbers():
        small.model.get_output_embeddings().weight.data.neg_()
        start()

    monkeypatch.setattr(small._batcher, "start", other_numbers)
    chunks, _ = meets(small, text, other, 12, **REQUESTS["greedy"])
    small.model.get_output_embeddings().weight.data.copy_(original)

    assert "".join(chunks).startswith(kept.rstrip("\ufffd")) and "".join(chunks) != want


def test_only_one_of_two_that_come_together_runs_alone():
    gate = engine_module._Gate()
    with gate.at_once() as one:
        assert one is not None
        with gate.at_once() as two:
            assert two is None
    with gate.shared(lambda: None, lambda: None), gate.at_once() as late:
        assert late is None
    with gate.at_once() as again:
        assert again is not None


@pytest.mark.parametrize("length, order", [(9, ["second", "first"]), (300, ["first", "second"])], ids=["shorter", "longer"])
def test_the_shorter_prompt_is_read_first(small, length, order, monkeypatch):
    """ The one that moves in is read again; a short question does not wait for that. """
    joined, add = [], small._batcher.manager.add_request
    monkeypatch.setattr(small._batcher.manager, "add_request", lambda **r: joined.append(r["max_new_tokens"]) or add(**r))
    second = threading.Thread(target=lambda: list(ask(small, words(small, length, 2), temperature=0.0, max_new_tokens=6)))
    calls = []

    def call(*_):
        calls.append(1)
        if len(calls) == 2:
            second.start()
            while not small._gate._shared_waiting:
                threading.Event().wait(0.002)

    hook = small.model.register_forward_hook(call)
    list(ask(small, words(small, 100, 1), temperature=0.0))
    second.join(60)
    hook.remove()
    assert ["second" if most == 6 else "first" for most in joined] == order
    assert small._batcher.moving is None


def test_a_client_that_leaves_frees_the_model(small):
    chunks = ask(small, words(small, 10, 1), temperature=0.0)
    next(chunks)
    chunks.close()
    assert small._gate.look()[1] and "".join(ask(small, words(small, 10, 1), temperature=0.0))
