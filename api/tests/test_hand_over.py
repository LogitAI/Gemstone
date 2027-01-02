"""
A drafted reply gives the model up when another request waits to join the batch, and goes on in the batch
(SPEC S1.18, #307): the second request does not wait for the first one's whole reply, and neither reply changes.
The tiny random models of test_dflash.py; no network.
"""
import threading

import pytest

from api.src.main import engine as engine_module
from api.tests.conftest import CHAT_TEMPLATE, TEST_DEVICE
from api.tests.test_dflash import BLOCK, drafter_folder, oracle, run, target_folder  # noqa: F401  (fixtures)

LONG, SHORT = "w3 w14 w15 w9", "w2 w7 w18 w28"
LENGTH = 90
REQUESTS = {"greedy": dict(temperature=0), "seeded": dict(temperature=0.8, top_p=0.95, top_k=40, seed=7)}


@pytest.fixture(scope="module")
def pair(target_folder, drafter_folder):  # noqa: F811
    import torch

    pair = engine_module.Engine(
        target_folder, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE, batching=True,
        kv_cache_tokens=256, local_files_only=True, assistant_model=drafter_folder)
    assert pair.batching, pair.batching_unavailable
    yield pair
    pair.close()


def ask(pair, prompt, **request):
    return pair([{"role": "user", "content": prompt}], **{"max_new_tokens": LENGTH, **request})


@pytest.fixture
def meet(pair):
    """
    `meet(after, first, second)`: the text of a drafted request, and of one that comes in the middle of the
    first one's `after`-th block. `meet.order` tells whose chunks came when, `meet.blocks` how many were drafted.
    """
    hooks, errors = [], []

    def go(after, first, second=None, prompt=LONG, consume=None):
        second = {"temperature": 0, "max_new_tokens": 6, **(second or {})}
        meet.order, meet.blocks, texts = [], 0, {"first": "", "second": ""}
        gate = pair._gate

        def reads(name, chunks):
            try:
                for chunk in chunks:
                    meet.order.append(name)
                    texts[name] += chunk
            except BaseException as error:
                errors.append(error)

        other = threading.Thread(target=reads, args=("second", ask(pair, SHORT, **second)))

        def comes(*_):
            meet.blocks += 1
            if meet.blocks == after:
                other.start()
                while not (gate._shared_waiting or gate._exclusive_waiting):
                    assert other.is_alive()
                    threading.Event().wait(0.002)

        while hooks:
            hooks.pop().remove()
        hooks.append(pair._assistant_model.register_forward_hook(comes))
        chunks = ask(pair, prompt, draft=True, **first)
        (consume or (lambda chunks: reads("first", chunks)))(chunks)
        other.join(60)
        assert not other.is_alive() and not errors, errors
        assert not (gate._shared or gate._exclusive or gate._shared_waiting)
        return texts["first"], texts["second"]

    meet = go
    yield go
    for hook in hooks:
        hook.remove()


@pytest.mark.parametrize("kind", REQUESTS)
@pytest.mark.parametrize("after, right", [(1, None), (3, "random weights"), (4, [2, 0, 5, 1, 3])])
def test_neither_reply_changes_and_the_second_does_not_wait(pair, meet, monkeypatch, kind, after, right):
    """
    The order is that of the batch's steps. When the reading threads get their turn says nothing: so the first
    reply goes on only when the second request is there too, which never happens if that waits for the first.
    """
    request = REQUESTS[kind]
    plain = run(pair, LONG, monkeypatch, True, max_new_tokens=LENGTH, **request)
    assert plain[0] == "".join(ask(pair, LONG, **request)) and len(plain[2]) == LENGTH
    short = "".join(ask(pair, SHORT, temperature=0, max_new_tokens=6))
    if right != "random weights":
        oracle(pair, monkeypatch, plain[1], plain[2], right)
    joined, steps, both, manager = [], [], threading.Event(), pair._batcher.manager
    add_request, get_result = manager.add_request, manager.get_result

    def add(**request):
        joined.append(request["request_id"])
        if len(joined) == 2:
            both.set()
        assert both.wait(20), "the second request waits for the whole reply of the first"
        return add_request(**request)

    def get(*args, **kwargs):
        result = get_result(*args, **kwargs)
        if result is not None:
            steps.append(result.request_id)
        return result

    monkeypatch.setattr(manager, "add_request", add)
    monkeypatch.setattr(manager, "get_result", get)

    assert meet(after, request) == (plain[0], short)

    assert meet.blocks == after  # not one block was drafted once the other request was there
    last = {request: len(steps) - 1 - steps[::-1].index(request) for request in joined}
    first, second = sorted(joined, key=steps.count, reverse=True)
    assert last[second] < last[first]


def test_a_request_without_a_seed_keeps_its_own(pair, meet, monkeypatch):
    class Fixed:
        def randrange(self, _):
            return 21

    request = dict(temperature=0.9, top_k=0, top_p=1.0, min_p=0.0)
    expected = "".join(ask(pair, LONG, seed=21, **request))
    monkeypatch.setattr(engine_module.random, "SystemRandom", Fixed)
    assert meet(2, request)[0] == expected


def test_a_character_split_by_the_hand_over_arrives_whole(pair, meet, monkeypatch):
    """ A token is one byte here and a character three, and with random weights a block gives one token. """
    whole = ("가나다라마바사아자차카타파하" * 3)[:LENGTH // 3]
    monkeypatch.setattr(
        pair.tokenizer, "decode",
        lambda tokens, **_: whole.encode()[:len(tokens)].decode(errors="replace"), raising=False)
    for after in (3, 4, 5):
        assert meet(after, REQUESTS["greedy"])[0] == whole
        assert meet.blocks == after


def test_a_reply_that_is_complete_is_not_handed_over(pair, meet, monkeypatch):
    plain = run(pair, LONG, monkeypatch, True, max_new_tokens=1 + 2 * BLOCK, temperature=0)
    oracle(pair, monkeypatch, plain[1], plain[2], None)
    joined = []
    monkeypatch.setattr(pair._batcher.manager, "add_request", recording(pair._batcher.manager.add_request, joined))
    text, _ = meet(2, dict(temperature=0, max_new_tokens=1 + 2 * BLOCK))

    assert text == plain[0] and meet.blocks == 2
    assert len(joined) == 1  # the second request alone


def recording(add_request, joined):
    def add(**request):
        joined.append(request["request_id"])
        return add_request(**request)
    return add


@pytest.mark.parametrize("request_", [
    dict(temperature=1.0, typical_p=0.9, seed=11), dict(temperature=0, repeat_penalty=1.2),
    dict(temperature=0, max_new_tokens=300)], ids=["typical_p", "repeat_penalty", "too long for the batch"])
def test_what_the_batch_cannot_serve_runs_to_its_end(pair, meet, request_):
    expected = "".join(ask(pair, LONG, draft=False, **request_))
    assert meet(2, request_)[0] == expected
    assert meet.blocks > 2 and "first" not in meet.order[meet.order.index("second"):]


def test_a_request_that_needs_the_model_alone_does_not_stop_the_draft(pair, meet):
    """ It would wait for the batch as well, and the first reply would lose its drafts for nothing. """
    meet(2, REQUESTS["greedy"], dict(draft=True))
    assert meet.blocks > 3


def test_the_reply_does_not_time_out_at_the_hand_over(pair, meet, monkeypatch):
    expected = "".join(ask(pair, LONG, temperature=0))
    monkeypatch.setattr(pair._batcher, "queue_timeout", 30)
    waits = []
    wait_for = pair._gate._cond.wait_for
    monkeypatch.setattr(pair._gate._cond, "wait_for",
                        lambda *a: waits.append(threading.current_thread()) or wait_for(*a), raising=False)
    assert meet(2, REQUESTS["greedy"])[0] == expected
    # The first request waited for the gate once, when it began.
    assert waits.count(threading.current_thread()) == 1


def test_a_consumer_that_leaves_after_the_hand_over_frees_the_model(pair, meet):
    def leaves(chunks):
        for count, _ in enumerate(chunks):
            if count == 12:
                chunks.close()
                break

    meet(3, dict(temperature=0, max_new_tokens=200), consume=leaves)
    assert pair._batcher._queues == {} and "".join(ask(pair, SHORT, draft=True, max_new_tokens=4))


def test_cancelling_after_the_hand_over(pair, meet):
    cancel, got = threading.Event(), []

    def cancels(chunks):
        for chunk in chunks:
            got.append(chunk)
            if len(got) == 12:
                cancel.set()

    meet(3, dict(temperature=0, max_new_tokens=200, cancel=cancel), consume=cancels)
    assert 12 <= len(got) < 100
