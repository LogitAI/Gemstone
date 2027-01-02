"""
The exclusive path on a model that torchnative compiles in the background (SPEC S1.11).

A reply must be the one the uncompiled model gives: while the compile runs, with its graphs, and
through the turns of a session. PyTorch must not get another path, so the session logic on a
preallocated cache is checked there with the engine's own model in the compiled one's place.
"""
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from api.src.main import kv_cache
from api.src.main.kv_cache import (
    _copy_into, cache_length, cache_memory_bytes, can_rewind, growing_cache, rewind, shorten, static_cache, takes_static_cache,
)
from api.src.main.settings import SessionKVCache

from .conftest import CHAT_TEMPLATE, TEST_MODEL, ALLOW_DOWNLOAD, capability_skip_reason, is_torchnative

ASK = [{"role": "user", "content": "The lighthouse keeper looked at the sea and"}]
SAMPLED = dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.0, seed=11, max_new_tokens=24)
GREEDY = dict(temperature=0.0, max_new_tokens=24)


def _reply(engine, messages, **settings):
    # An own cache for the request puts it on the exclusive path, as the chat app's requests are.
    settings.setdefault("session_kv", SessionKVCache())
    return "".join(engine(messages, **settings))


def _talk(engine, settings):
    """ A session: three turns, then the second question asked differently, which rewinds the cache. """
    kv, messages, replies = SessionKVCache(), [], []
    for question in ("Name a bird.", "And one that cannot fly?", "Where does it live?"):
        messages.append({"role": "user", "content": question})
        replies.append(_reply(engine, messages, session_kv=kv, **settings))
        messages.append({"role": "assistant", "content": replies[-1]})
    messages[2:] = [{"role": "user", "content": "And a fish?"}]
    replies.append(_reply(engine, messages, session_kv=kv, **settings))
    return replies, kv


class _Uncompiled:
    """ The engine without the compiled model, for the replies to compare with. """

    def __init__(self, engine):
        self.engine = engine

    def __enter__(self):
        self.held, self.engine._compiled = self.engine._compiled, None

    def __exit__(self, *_):
        self.engine._compiled = self.held


@pytest.fixture
def stand_in(engine, monkeypatch):
    """
    The engine with a copy of its own model where the compiled one would be, on transformers' cache:
    torchnative's grows by the hand of the compiled model.
    """
    from transformers.cache_utils import StaticCache

    monkeypatch.setattr(kv_cache, "_new_static", lambda model, room: StaticCache(config=model.config, max_cache_len=room))
    held, engine._compiled = engine._compiled, copy.copy(engine.model)
    engine._compiled.torchnative_compile = {"background": SimpleNamespace(busy=nullcontext, ready=True)}
    yield engine
    engine._compiled = held


def test_pytorch_compiles_nothing(engine):
    if is_torchnative():
        pytest.skip("this is torchnative")
    assert engine._compiled is None


@pytest.mark.parametrize("settings", [GREEDY, SAMPLED], ids=["greedy", "sampled"])
def test_a_session_on_a_preallocated_cache_gives_the_same_replies(stand_in, settings):
    with _Uncompiled(stand_in):
        want, _ = _talk(stand_in, settings)
    got, kv = _talk(stand_in, settings)
    assert got == want
    assert kv.past_key_values.is_compileable, "the session did not use the preallocated cache"


def test_a_session_changes_between_the_two_kinds_of_cache(stand_in):
    kv, messages = SessionKVCache(), list(ASK)
    want_kv, want_messages = SessionKVCache(), list(ASK)
    for turn in range(4):
        with _Uncompiled(stand_in):
            want = _reply(stand_in, want_messages, session_kv=want_kv, **GREEDY)
        if turn % 2:
            with _Uncompiled(stand_in):
                got = _reply(stand_in, messages, session_kv=kv, **GREEDY)
        else:
            got = _reply(stand_in, messages, session_kv=kv, **GREEDY)
        assert got == want, f"turn {turn}"
        for talk, reply in ((messages, got), (want_messages, want)):
            talk += [{"role": "assistant", "content": reply}, {"role": "user", "content": "Go on."}]


def test_until_the_graphs_are_there_a_session_has_a_growing_cache(stand_in):
    background = stand_in._compiled.torchnative_compile["background"]
    with _Uncompiled(stand_in):
        want, _ = _talk(stand_in, GREEDY)
    background.ready = False
    kv, messages, replies = SessionKVCache(), [], []
    for turn, question in enumerate(("Name a bird.", "And one that cannot fly?", "Where does it live?")):
        background.ready = turn == 2  # the compile ends during the session
        messages.append({"role": "user", "content": question})
        replies.append(_reply(stand_in, messages, session_kv=kv, **GREEDY))
        messages.append({"role": "assistant", "content": replies[-1]})
        assert bool(kv.past_key_values.is_compileable) == background.ready, f"turn {turn}"
    assert replies == want[:3]


def test_a_session_over_the_budget_goes_on_with_the_beginning_it_kept(stand_in, monkeypatch):
    """ On both kinds of cache: the replies are those of a session without a limit. """
    background = stand_in._compiled.torchnative_compile["background"]
    for background.ready in (False, True):
        monkeypatch.setenv("GEMSTONE_MAX_SESSION_KV_MEMORY", "0")
        want, whole = _talk(stand_in, GREEDY)
        each = whole.memory_bytes // whole.seq_length()
        monkeypatch.setenv("GEMSTONE_MAX_SESSION_KV_MEMORY", str(each * 20))
        got, kept = _talk(stand_in, GREEDY)
        assert got == want
        assert whole.seq_length() > 20 == kept.seq_length() == len(kept.token_ids)


def test_the_cache_grows_rewinds_and_counts_only_what_it_holds(engine):
    import torch

    model = engine.model
    assert takes_static_cache(model)
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    with torch.no_grad():
        small = static_cache(model, 8)
        model(ids, past_key_values=small, use_cache=True)
        assert static_cache(model, 8, small) is small
        large = static_cache(model, 100, small)
        moving = growing_cache(model, large)
        assert cache_length(large) == cache_length(moving) == 6
        assert cache_memory_bytes(large) == cache_memory_bytes(small) > 0
        size = lambda cache: cache.layers[0].keys.element_size()  # noqa: E731
        assert cache_memory_bytes(large) * size(moving) == cache_memory_bytes(moving) * size(large)
        for cache in (large, moving):
            rewind(cache, 3)
            assert cache_length(cache) == 3
        want = model(torch.tensor([[5, 6, 7, 20, 21]]), use_cache=True).logits[:, -1]
        for cache in (large, moving):
            got = model(torch.tensor([[20, 21]]), past_key_values=cache, use_cache=True,
                        attention_mask=torch.ones(1, 5, dtype=torch.long)).logits[:, -1]
            near = 1e-3 if large.layers[0].keys.dtype == torch.float32 else 2e-2  # torchnative may keep float16
            assert torch.allclose(got, want, atol=near) and int(got.argmax()) == int(want.argmax())


def test_a_shortened_cache_goes_on_as_if_it_had_read_no_more(engine):
    import torch

    model, ids = engine.model, torch.tensor([[5, 6, 7, 8, 9, 10]])
    with torch.no_grad():
        want = model(torch.tensor([[5, 6, 7, 20, 21]]), use_cache=True).logits[:, -1]
        preallocated = static_cache(model, 8)
        model(ids, past_key_values=preallocated, use_cache=True)
        for cache in (preallocated, growing_cache(model, preallocated)):
            shorten(cache, 3)
            assert cache_length(cache) == 3
            if hasattr(cache, "torchnative_most"):  # its unused space is empty again
                assert not cache.layers[0].keys[:, :, 3:].any() and cache.layers[0].keys[:, :, :3].any()
            got = model(torch.tensor([[20, 21]]), past_key_values=cache, use_cache=True,
                        attention_mask=torch.ones(1, 5, dtype=torch.long)).logits[:, -1]
            near = 1e-3 if preallocated.layers[0].keys.dtype == torch.float32 else 2e-2  # torchnative may keep float16
            assert torch.allclose(got, want, atol=near) and int(got.argmax()) == int(want.argmax())


@pytest.mark.torchnative_only
def test_a_model_with_sliding_windows_gets_the_same_replies_from_its_graphs(tmp_path):
    """ Gemma 4 (tiny, random weights, a window of 8 tokens), through both kinds of cache and rewinds. """
    import torch
    from api.src.main.engine import Engine

    from .test_gemma4_assistant import WINDOW, make_target

    try:
        from torchnative.compile import static_cache as _  # noqa: F401
    except ImportError:
        pytest.skip("this torchnative compiles no sliding-window layers")
    engine = Engine(make_target(tmp_path), dtype=torch.float32, chat_template=CHAT_TEMPLATE, batching=False, local_files_only=True)
    try:
        background, compiler = engine._compiled.torchnative_compile["background"], engine._compiled.torchnative_compile["engine"]
        with _Uncompiled(engine):
            want = [_talk(engine, settings)[0] for settings in (GREEDY, SAMPLED)]
        assert background.wait(300), background.error
        made, missed = compiler.stats["translate"], compiler.stats.get("missed", 0)
        for settings, replies in zip((GREEDY, SAMPLED), want):
            got, kv = _talk(engine, settings)
            assert got == replies and kv.past_key_values.is_compileable
            assert cache_length(kv.past_key_values) > 3 * WINDOW
        assert compiler.stats["translate"] == made
        # A torchnative before thisisthepy/torchnative#645 reads a session's first token uncompiled.
        assert compiler.stats.get("missed", 0) <= missed + 2
        # The compile ends during a session: its cache, of which the window has kept the end only, goes on.
        kv, messages, replies = SessionKVCache(), [], []
        for turn, question in enumerate(("Name a bird.", "And one that cannot fly?", "Where does it live?")):
            messages.append({"role": "user", "content": question})
            with _Uncompiled(engine) if turn == 0 else nullcontext():
                replies.append(_reply(engine, messages, session_kv=kv, **SAMPLED))
            messages.append({"role": "assistant", "content": replies[-1]})
        assert replies == want[1][:3]
    finally:
        engine.close()


def test_the_next_load_takes_the_graphs_of_the_last_one(tmp_path, monkeypatch):
    """ With `graphs_dir`; Gemma 4 with its drafter (both tiny, random weights), beside a model that batches. """
    import inspect

    import torch
    from api.src.main.engine import Engine

    from .test_gemma4_assistant import SHAPE, make_drafter, make_target

    # torchnative makes a drafter's graphs from 5 to 13 tokens held, below the window and above it. The window of
    # those tests, 8, lies among them, and then the graph below it is not seen again. Real ones have 512 and more.
    monkeypatch.setitem(SHAPE, "sliding_window", 32)

    try:
        from torchnative.compile import in_background
    except ImportError:
        pytest.skip("this torchnative compiles nothing")
    if "cache_dir" not in inspect.signature(in_background).parameters:
        pytest.skip("this torchnative keeps no graphs (torchnative#639)")
    from api.src.main import batch_attention
    batch_attention._register()  # as an engine with batching does, for the whole process
    target, drafter, graphs = make_target(tmp_path / "target"), make_drafter(tmp_path / "drafter"), tmp_path / "graphs"
    want = None
    for load in (1, 2):
        engine = Engine(target, dtype=torch.float32, chat_template=CHAT_TEMPLATE, batching=False, local_files_only=True,
                        assistant_model=drafter, graphs_dir=str(graphs))
        try:
            with _Uncompiled(engine):
                want = want or _reply(engine, list(ASK), **GREEDY)
            compiled = engine._compiled.torchnative_compile
            if load == 2:  # at once: the reply waits for the graphs, and takes them
                assert _reply(engine, list(ASK), **GREEDY) == want
                assert compiled["background"].ready and compiled["engine"].stats["hit"] > 0
            assert compiled["background"].wait(300), compiled["background"].error
            assert len(list(graphs.iterdir())) == 1
            assert (compiled["engine"].stats["translate"] == 0) == (load == 2)
            for draft in (False, True):
                assert _reply(engine, list(ASK), draft=draft, **GREEDY) == want
        finally:
            engine.close()


@pytest.mark.parametrize("ends", ["ready", "compiles", "failed", "cancelled", "too long"])
def test_a_reply_waits_for_kept_graphs_and_for_nothing_else(ends):
    import threading
    import time
    from api.src.main.engine import Engine

    looked, cancel = [], threading.Event()

    class Background:
        ready, error = False, None

        def wait(self, timeout):
            looked.append(timeout)
            if len(looked) == 3:
                self.ready = ends == "ready"
                self.error = ValueError() if ends == "failed" else None
                stats["translate"] = int(ends == "compiles")
                if ends == "cancelled":
                    cancel.set()
            time.sleep(0.001)
            return self.ready

    stats, engine = {"translate": 0}, Engine.__new__(Engine)
    engine._compiled = SimpleNamespace(torchnative_compile={"background": Background(), "engine": SimpleNamespace(stats=stats)})
    engine._wait_for_kept_graphs(cancel)
    assert not looked, "nothing was kept, so the graphs come from a compile"
    engine._graphs_were_kept = True
    engine._wait_for_kept_graphs(cancel, most=0.1 if ends == "too long" else 60)
    assert len(looked) == 3 or ends == "too long" and len(looked) > 3
    looked.clear()
    cancel.clear()
    engine._wait_for_kept_graphs(cancel, most=0)
    assert bool(looked) == (ends == "cancelled"), "one wait for each load"


def test_what_a_window_dropped_is_not_rewound_to(engine):
    """ A cache made from one whose sliding window kept the last tokens only. """
    import torch
    from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer, StaticCache, StaticLayer

    layer = DynamicSlidingWindowLayer(sliding_window=4)
    states = torch.arange(10.0).view(1, 1, 10, 1)
    for part in (states[:, :, :7], states[:, :, 7:]):
        layer.update(part, part)
    start = DynamicCache()
    start.layers = [layer]
    made = StaticCache(config=engine.model.config, max_cache_len=16)
    made.layers = [StaticLayer(16)]
    _copy_into(made, start, 10)
    assert cache_length(made) == 10
    assert made.layers[0].keys[0, 0, :, 0].tolist() == [0.0] * 7 + [7.0, 8.0, 9.0] + [0.0] * 6
    assert can_rewind(made, 10) and not can_rewind(made, 9)


@pytest.mark.torchnative_only
def test_a_cache_in_float16_moves_between_both_kinds(engine):
    """ torchnative keeps float32 keys and values in float16 (torchnative#638); a growing cache gets float32. """
    import torch
    from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer

    half = pytest.importorskip("torchnative.compile.half")
    from torchnative.compile import static_cache as new

    config = engine.model.config
    with torch.no_grad():
        kept = new(config, 16, dtype=torch.float16)
        engine.model(torch.tensor([[5, 6, 7, 8]]), past_key_values=kept, use_cache=True)
        assert kv_cache._static_layers(kept)
        assert cache_memory_bytes(kept) * 2 == cache_memory_bytes(growing_cache(engine.model, kept))
        moving = growing_cache(engine.model, kept)
        assert moving.layers[0].keys.dtype == torch.float32
        engine.model(torch.tensor([[9]]), past_key_values=moving, use_cache=True)
        shorten(kept, 2)
        assert cache_length(kept) == 2 and kept.layers[0].keys.dtype == torch.float16
    # From a window that kept its last tokens only, with a number that float16 has not.
    window = DynamicSlidingWindowLayer(sliding_window=4)
    window.update(*[torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 1e6]).view(1, 1, 6, 1)] * 2)
    start, made = DynamicCache(), new(config, 16, dtype=torch.float16)
    start.layers, made.layers = [window], [half.half_layer()(16)]
    _copy_into(made, start, 6)
    assert made.layers[0].keys[0, 0, :6, 0].tolist() == [0.0, 0.0, 0.0, 4.0, 5.0, 65504.0]


@pytest.mark.parametrize(("platform", "asked", "kept"), [
    ("darwin", None, "0"), ("linux", None, "0"), ("win32", None, "0"), ("darwin", "1", "1"), ("android", None, None), ("ios", None, None),
    ("android", "0", "0")])
def test_a_computer_keeps_float32_and_a_phone_what_torchnative_takes(monkeypatch, platform, asked, kept):
    import os
    from api.src.main import engine, registry

    monkeypatch.setenv("TORCHNATIVE_KV_FLOAT16", asked or "")  # so that it is put back afterwards
    if asked is None:
        monkeypatch.delenv("TORCHNATIVE_KV_FLOAT16")
    monkeypatch.setattr(registry.sys, "platform", platform)
    engine._keep_replies_the_same()
    assert os.environ.get("TORCHNATIVE_KV_FLOAT16") == kept


@pytest.mark.real_model
@pytest.mark.torchnative_only
@pytest.mark.parametrize("quantization", [None, "q8_0", "q4_0"])
def test_replies_are_the_same_during_the_compile_and_with_its_graphs(quantization):
    import torch
    from api.src.main.engine import Engine

    reason = capability_skip_reason("background_compile") or (quantization and capability_skip_reason("quantization"))
    if reason:
        pytest.skip(reason)
    engine = Engine(TEST_MODEL, dtype=torch.float32, chat_template=CHAT_TEMPLATE, quantization=quantization,
                    batching=False, local_files_only=not ALLOW_DOWNLOAD)
    try:
        background, compiler = engine._compiled.torchnative_compile["background"], engine._compiled.torchnative_compile["engine"]
        with _Uncompiled(engine):
            want = [_reply(engine, ASK, **settings) for settings in (GREEDY, SAMPLED)]
            talk = _talk(engine, SAMPLED)[0]
        assert not background._done.is_set(), "the compile was over before the first reply: this test saw nothing of it"
        during = 0
        while not background._done.is_set():
            assert _reply(engine, ASK, **(GREEDY, SAMPLED)[during % 2]) == want[during % 2], "another reply during the compile"
            during += 1
            background.wait(2)  # it rests while a reply runs: leave it time in between
        assert during and background.ready, background.error
        made = compiler.stats["translate"]
        missed = compiler.stats.get("missed", 0)
        assert [_reply(engine, ASK, **settings) for settings in (GREEDY, SAMPLED)] == want
        assert _talk(engine, SAMPLED)[0] == talk
        # Replies of new lengths, a session and a rewind: no request compiles, none runs without a graph.
        assert compiler.stats["translate"] == made
        # A model whose last layers share keys and values reads a session's first token uncompiled: three sessions.
        shares = getattr(engine.model.config.get_text_config(decoder=True), "num_kv_shared_layers", 0)
        assert compiler.stats.get("missed", 0) == missed + (3 if shares else 0)
    finally:
        engine.close()
    assert engine._compiled is None and _reply(engine, ASK, **GREEDY) == want[0]
