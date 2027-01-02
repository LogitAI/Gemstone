"""
Continuous batching (SPEC S1.12) on a paged KV cache (S1.13).

Concurrent requests to one engine run in one batch instead of waiting for each other, and batching
does not change results: greedy output equals sequential generation, and a seeded sample is the
same whether or not the request shared its batch. Cancelling or closing one stream removes only
that request.
"""
import threading
import time

import pytest

from api.tests.conftest import ALLOW_DOWNLOAD, CHAT_TEMPLATE, TEST_DEVICE, TEST_MODEL

# On torchnative these skip, naming the reason, when the build cannot batch (conftest.py).
pytestmark = pytest.mark.needs_batching

PROMPTS = [
    [{"role": "user", "content": "The capital of France is"}],
    [{"role": "user", "content": "Once upon a time, there was"}],
    [{"role": "user", "content": "The best way to learn Python is"}],
    [{"role": "user", "content": "My favourite fruit is"}],
]
GREEDY = dict(temperature=0, max_new_tokens=16)
SAMPLED = dict(temperature=1.0, top_p=0.9, top_k=50, min_p=0.0, max_new_tokens=16)


def generate(engine, messages, **kwargs):
    return "".join(engine(messages, **{**GREEDY, **kwargs}))


def run_concurrently(engine, calls, timeout=300):
    """
    Run `engine(messages, **kwargs)` for every `(messages, kwargs)` in `calls`, each on its own
    thread, all released at once. Returns, per call, the chunks and the time each one arrived.
    """
    barrier = threading.Barrier(len(calls))
    chunks = [[] for _ in calls]
    times = [[] for _ in calls]
    errors = []

    def run(i, messages, kwargs):
        try:
            barrier.wait()
            for chunk in engine(messages, **{**GREEDY, **kwargs}):
                chunks[i].append(chunk)
                times[i].append(time.monotonic())
        except Exception as e:  # surfaced below
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i, m, kw), daemon=True) for i, (m, kw) in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads), "a concurrent request did not finish"
    return chunks, times


def test_engine_batches_by_default(engine):
    assert engine.batching, engine.batching_unavailable


def test_two_concurrent_greedy_requests_equal_sequential(engine):
    expected = [generate(engine, messages) for messages in PROMPTS[:2]]

    chunks, _ = run_concurrently(engine, [(messages, {}) for messages in PROMPTS[:2]])

    assert ["".join(c) for c in chunks] == expected


def test_four_concurrent_greedy_requests_equal_sequential(engine):
    expected = [generate(engine, messages) for messages in PROMPTS]

    chunks, _ = run_concurrently(engine, [(messages, {}) for messages in PROMPTS])

    assert ["".join(c) for c in chunks] == expected


def test_concurrent_requests_overlap_in_time(engine):
    # Serialised requests would finish one before the other produces anything. Batched requests
    # have all produced output before either of them finishes.
    calls = [(messages, dict(max_new_tokens=24)) for messages in PROMPTS[:2]]

    _, times = run_concurrently(engine, calls)

    assert all(times), "every request must produce output"
    first_chunks = max(t[0] for t in times)
    first_finish = min(t[-1] for t in times)
    assert first_chunks < first_finish


def test_requests_without_a_token_limit_batch_and_overlap(engine, monkeypatch):
    # `max_new_tokens=0` is what every entry point sends by default: "as many as fit". It must not
    # push the request to the exclusive path (one at a time) because the context length exceeds
    # the paged KV cache (#111): its budget is capped to the cache, so it joins the batch.
    batched = []
    stream = engine._batcher.stream

    def spy(input_ids, max_new_tokens, *rest, **kwargs):
        batched.append(max_new_tokens)
        return stream(input_ids, max_new_tokens, *rest, **kwargs)

    monkeypatch.setattr(engine._batcher, "stream", spy)
    wanted = 24  # the model would otherwise run to the cache's end, so each request stops itself
    times = [[] for _ in range(2)]
    errors = []
    barrier = threading.Barrier(2)

    def run(i):
        cancel = threading.Event()
        try:
            barrier.wait()
            for _ in engine(PROMPTS[i], cancel=cancel, temperature=0, max_new_tokens=0):
                times[i].append(time.monotonic())
                if len(times[i]) >= wanted:
                    cancel.set()
                    break
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads), "a concurrent request did not finish"
    assert len(batched) == 2, "both requests must take the batched path"
    assert all(0 < budget <= engine._batcher.kv_cache_tokens for budget in batched), batched
    assert all(times), "every request must produce output"
    assert max(t[0] for t in times) < min(t[-1] for t in times)


def test_same_seed_sample_is_identical_batched_or_alone(engine):
    alone = generate(engine, PROMPTS[0], seed=7, **SAMPLED)
    other_alone = generate(engine, PROMPTS[1], seed=11, **SAMPLED)

    chunks, _ = run_concurrently(engine, [
        (PROMPTS[0], dict(seed=7, **SAMPLED)),
        (PROMPTS[1], dict(seed=11, **SAMPLED)),
        (PROMPTS[2], {}),  # a greedy neighbour in the same batch
    ])

    assert "".join(chunks[0]) == alone
    assert "".join(chunks[1]) == other_alone
    assert "".join(chunks[2]) == generate(engine, PROMPTS[2])


def test_same_seed_sample_is_identical_batched_or_exclusive(engine, monkeypatch):
    # FT7 (#182): both paths draw with the per-request sampler, so a seed gives the same tokens
    # whichever path the request takes.
    monkeypatch.setattr(engine, "alone_first", False)
    batched = generate(engine, PROMPTS[0], seed=7, **SAMPLED)
    monkeypatch.setattr(engine, "_batcher", None)  # the same request on the exclusive path
    exclusive = generate(engine, PROMPTS[0], seed=7, **SAMPLED)

    assert batched.strip() and exclusive == batched


def test_cancel_and_close_remove_only_their_own_request(engine):
    long = dict(max_new_tokens=64)
    full = list(engine(PROMPTS[0], **{**GREEDY, **long}))
    assert len(full) >= 8, "precondition: the uncancelled reply streams many chunks"
    expected = generate(engine, PROMPTS[1], max_new_tokens=32)

    cancel = threading.Event()
    cancelled, closed, kept = [], [], []
    errors = []
    barrier = threading.Barrier(3)

    def cancelled_request():
        try:
            barrier.wait()
            for chunk in engine(PROMPTS[0], cancel=cancel, **{**GREEDY, **long}):
                cancelled.append(chunk)
                if len(cancelled) == 2:
                    cancel.set()
        except Exception as e:
            errors.append(e)

    def closed_request():
        try:
            barrier.wait()
            stream = engine(PROMPTS[0], **{**GREEDY, **long})
            for chunk in stream:
                closed.append(chunk)
                if len(closed) == 2:
                    break
            stream.close()
        except Exception as e:
            errors.append(e)

    def kept_request():
        try:
            barrier.wait()
            kept.extend(engine(PROMPTS[1], **{**GREEDY, "max_new_tokens": 32}))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=f, daemon=True) for f in (cancelled_request, closed_request, kept_request)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads)
    assert len(cancelled) < len(full)
    assert len(closed) == 2
    assert "".join(kept) == expected
    # The engine still serves requests afterwards.
    assert generate(engine, PROMPTS[1], max_new_tokens=32) == expected


def test_batched_decode_runs_on_plain_sdpa(engine, monkeypatch):
    """
    #74: the batch's attention reaches torchnative's decode SDPA kernel only through
    `F.scaled_dot_product_attention` under the plain `sdpa` name. A transformers upgrade that
    reroutes the default (`sdpa_paged`) elsewhere fails here.
    """
    import torch.nn.functional as F

    assert engine.batching
    model = engine.model
    original = F.scaled_dot_product_attention
    calls = []

    def counting(q, k, v, *args, **kwargs):
        calls.append((q.dim(), k.dim(), v.dim(), model.config._attn_implementation))
        return original(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", counting)
    monkeypatch.setattr(engine, "alone_first", False)
    run_concurrently(engine, [(PROMPTS[0], {}), (PROMPTS[1], {})])

    assert calls, "the batched decode never called F.scaled_dot_product_attention"
    assert all(c == (4, 4, 4, "sdpa") for c in calls), set(calls)


def test_a_request_in_a_batch_attends_to_its_own_keys_only(engine, monkeypatch):
    """ #365: the keys of a step are as many as that request has, in memory of its own, and the text is as if alone. """
    import torch.nn.functional as F

    monkeypatch.setattr(engine, "alone_first", False)
    long = [{"role": "user", "content": "Once upon a time there was a small house in the forest, and in it " * 30}]
    calls = [(PROMPTS[0], dict(max_new_tokens=24)), (long, dict(max_new_tokens=40)), (PROMPTS[2], dict(max_new_tokens=8))]
    alone = [generate(engine, messages, **kwargs) for messages, kwargs in calls]
    original, seen = F.scaled_dot_product_attention, []

    def watching(query, key, *args, **kwargs):
        if query.shape[2] == 1:
            seen.append((key.shape[2], key.data_ptr()))
        return original(query, key, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", watching)
    for _ in range(2):  # the second batch gets the same places in transformers' pages
        chunks, _ = run_concurrently(engine, calls)
        assert ["".join(c) for c in chunks] == alone
    size = lambda messages: len(engine.tokenizer(engine.tokenizer.apply_chat_template(  # noqa: E731
        messages, chat_template=engine.chat_template, add_generation_prompt=True, tokenize=False))["input_ids"])
    whole = {size(messages) + step for messages, kwargs in calls for step in range(kwargs["max_new_tokens"])}  # 0: a prompt whose last token came alone
    assert {keys for keys, _ in seen} <= whole
    # And each step of each request is a call of its own: with one call for all, these would be missing.
    assert {size(messages) + step for messages, kwargs in calls for step in range(1, kwargs["max_new_tokens"] - 1)} <= {keys for keys, _ in seen}
    # Nothing is copied together for a step: every layer reads the same memory again, and a few of them per request.
    assert len({place for _, place in seen}) < len(seen) / 4
    assert engine._batcher.manager.batch_processor.cache.own_keys == {}  # freed with the batch


def test_the_keys_of_a_request_grow_and_never_belong_to_another():
    import torch
    from types import SimpleNamespace
    from api.src.main.batch_attention import _OwnKeys, _room

    allocator = SimpleNamespace(block_physical_stride=10, block_table={"a": [0, 2], "b": [1]})
    own, given = _OwnKeys(allocator), torch.randn(1, 2, 400, 4)
    for start, end in ((0, 30), (30, 64), (64, 65), (65, 400)):
        key, value = own.add(0, start, given[:, :, start:end], -given[:, :, start:end])
        assert torch.equal(key, given[:, :, :end]) and torch.equal(value, -given[:, :, :end])
    assert own.held[0][0][0].shape[2] == _room(400) == 512  # what it holds beyond its tokens is a quarter, and never a page more
    own.add(10, 0, given[:, :, :5], given[:, :, :5])
    assert set(own.held) == {0, 10}
    del allocator.block_table["a"]  # it has ended, and "c" gets its place
    allocator.block_table["c"] = [0]
    key, _ = own.add(0, 0, given[:, :, 7:9], given[:, :, 7:9])
    assert torch.equal(key, given[:, :, 7:9])
    with pytest.raises(RuntimeError, match="tokens in the cache"):
        own.add(0, 5, given[:, :, :1], given[:, :, :1])


def test_a_transformers_that_keeps_its_pages_another_way_keeps_its_own_attention(caplog):
    from types import SimpleNamespace
    from api.src.main.batch_attention import attend_to_own_keys

    def update(key_states, value_states, layer_idx, kwargs):
        raise AssertionError("not called here")

    fine = SimpleNamespace(block_physical_stride=10, block_table={}, index=0, layer_type="full_attention")
    assert attend_to_own_keys(SimpleNamespace(layer_to_allocator={0: fine}, update=update))
    shares = SimpleNamespace(num_kv_shared_layers=2)  # its last layers read the keys of others, without `update`
    assert not attend_to_own_keys(SimpleNamespace(layer_to_allocator={0: fine}, update=update), shares)
    without = SimpleNamespace(block_physical_stride=10, index=0, layer_type="full_attention")
    for cache in (SimpleNamespace(), SimpleNamespace(layer_to_allocator={}, update=update), SimpleNamespace(layer_to_allocator={0: fine}),
                  SimpleNamespace(layer_to_allocator={0: fine, 1: without}, update=update),
                  SimpleNamespace(layer_to_allocator={0: fine}, update=lambda keys, values, layer: None)):
        assert not attend_to_own_keys(cache) and not hasattr(cache, "own_keys")
    assert "slower attention" in caplog.text


@pytest.mark.real_model
def test_requests_that_do_not_fit_together_answer_as_if_alone():
    """ transformers' pages are the limit, as before: when they run out, it starts one of the requests anew. """
    import torch
    from api.src.main.batch_attention import _OwnKeys
    from api.src.main.engine import Engine

    small = Engine(TEST_MODEL, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE,
                   local_files_only=not ALLOW_DOWNLOAD, kv_cache_tokens=256, compiled=False)
    small.alone_first = False
    calls = [([{"role": "user", "content": f"{start} " + "and then the house in the forest was quiet " * 11}], dict(max_new_tokens=60))
             for start in ("One", "Two")]  # two pages of 64 tokens each, then three: four are there
    alone = [generate(small, messages, **kwargs) for messages, kwargs in calls]
    begun, add = [], _OwnKeys.add

    def watching(own, place, past, key, value):
        begun.append(past == 0)
        return add(own, place, past, key, value)

    _OwnKeys.add = watching
    try:
        chunks, _ = run_concurrently(small, calls)
    finally:
        _OwnKeys.add = add
        small.close()
    assert ["".join(c) for c in chunks] == alone
    assert sum(begun) > len(calls) * small.model.config.num_hidden_layers, "none was started anew: they fitted"
