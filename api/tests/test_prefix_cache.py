"""
A prompt that begins like an earlier one is not read again from the start, and the answer does not show it
(SPEC S1.12): the same tokens and the same bits as from an empty cache, and only for the same client.

Small models with random weights run here, uncompiled. What this cannot
see: the compiled path of torchnative and quantised weights, which was compared by hand (SPEC S1.12).
"""
import threading

import pytest
import torch

from api.src.main import engine as engine_module, prefix_cache, security
from api.src.main.kv_cache import cache_length
from api.src.main.prefix_cache import PrefixCaches

from .conftest import capability_skip_reason
from .test_gemma4_assistant import make_target, save_model

PART = 16


def small_llama(folder):
    from transformers import LlamaConfig, LlamaForCausalLM
    from .test_gemma4_assistant import VOCABULARY

    torch.manual_seed(3)
    return save_model(LlamaForCausalLM(LlamaConfig(
        vocab_size=VOCABULARY, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=2048, initializer_range=0.5)), folder)


def load(folder, monkeypatch, compiled=False):
    monkeypatch.setattr(prefix_cache, "PART", PART)
    monkeypatch.setattr(engine_module, "PART", PART)
    engine = engine_module.Engine(folder, dtype=torch.float32, batching=False, compiled=compiled,
                                  chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    engine.read = []
    engine.model.register_forward_pre_hook(
        lambda module, args, kwargs: engine.read.append(kwargs["input_ids"].shape[1]), with_kwargs=True)
    return engine


@pytest.fixture
def small(tmp_path, monkeypatch):
    return load(small_llama(tmp_path / "model"), monkeypatch)


def ask(engine, text, owner="a", **more):
    engine.read.clear()
    settings = dict(temperature=0.0, max_new_tokens=8)
    return "".join(engine([dict(role="user", content=text)], prefix_owner=owner, **dict(settings, **more)))


def words(engine, count, seed):
    """ A text of about `count` tokens. """
    generator = torch.Generator().manual_seed(seed)
    return engine.tokenizer.decode(torch.randint(5, 60, (count,), generator=generator).tolist())


def bits(engine):
    kept = engine._prefixes._kept[-1]
    n = len(kept.token_ids)
    return [(layer.keys[:, :, :n].clone(), layer.values[:, :, :n].clone())
            for layer in kept.cache.layers if getattr(layer, "keys", None) is not None and layer.keys.shape[2] >= n]


def test_the_answer_and_its_bits_are_those_of_an_empty_cache(small):
    begin, one, two = words(small, 100, 1), words(small, 30, 2), words(small, 45, 3)
    want = ask(small, begin + ' ' + two)
    cold, read_cold = bits(small), sum(small.read)
    small._prefixes.clear()

    ask(small, begin + ' ' + one)
    got = ask(small, begin + ' ' + two)

    assert got == want
    assert sum(small.read) <= read_cold - 5 * PART
    assert cold and all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(cold, bits(small)))


def test_a_sampled_answer_is_the_same_too(small):
    begin, end = words(small, 100, 1), words(small, 20, 2)
    settings = dict(temperature=0.9, top_p=0.95, seed=7, max_new_tokens=12)
    want = ask(small, begin + ' ' + end, **settings)
    small._prefixes.clear()
    ask(small, begin)
    assert ask(small, begin + ' ' + end, **settings) == want
    assert ask(small, begin + ' ' + end, **settings) == want  # the very same prompt again


def test_another_client_reads_everything_itself(small):
    text = words(small, 100, 1)
    ask(small, text)
    cold = list(small.read)
    ask(small, text, owner="b")
    assert small.read == cold
    ask(small, text, owner="a")
    assert sum(small.read) < sum(cold)


def test_a_client_that_leaves_while_its_prompt_is_read_stops_it(small):
    text, cancel = words(small, 200, 1), threading.Event()
    hook = small.model.register_forward_hook(lambda *_: cancel.set() if len(small.read) == 3 else None)
    assert ask(small, text, cancel=cancel) == ""
    hook.remove()
    assert small.read == [PART] * 3
    read_so_far = sum(small.read)
    want = ask(small, text)
    assert small.read[0] == PART and sum(small.read[:-7]) <= 200 + PART - read_so_far  # what was read is kept
    small._prefixes.clear()
    assert ask(small, text) == want


def test_a_prompt_of_which_nothing_may_be_kept_is_read_in_one_go(small):
    text = words(small, 100, 1)
    ask(small, text, owner=None)
    assert small.read[0] > 5 * PART and small._prefixes.memory_bytes == 0  # nobody's
    for setting in (dict(budget=0), dict(budget=1 << 30, most=0)):
        small._prefixes = PrefixCaches(**setting)
        ask(small, text)
        assert small.read[0] > 5 * PART and small._prefixes.memory_bytes == 0


@pytest.fixture
def needs_gemma4():
    reason = capability_skip_reason("gemma4")
    if reason:
        pytest.skip(reason)


def test_a_prompt_that_a_sliding_window_would_cut_is_read_in_one_go(needs_gemma4, tmp_path, monkeypatch):
    gemma = load(make_target(tmp_path / "gemma"), monkeypatch)
    window = gemma.model.config.get_text_config().sliding_window
    long, short = words(gemma, window + 3 * PART, 1), words(gemma, 3 * PART, 1)
    ask(gemma, long)
    assert gemma.read[0] > window and gemma._prefixes.memory_bytes == 0
    if 3 * PART + 20 < window:
        ask(gemma, short)
        assert gemma.read[0] == PART and gemma._prefixes.memory_bytes > 0


@pytest.fixture
def gemma(needs_gemma4, tmp_path, monkeypatch):
    """ Small, its prompts longer than its sliding window, and its graphs not there yet. """
    engine = load(make_target(tmp_path / "gemma"), monkeypatch, compiled=True)
    if engine._compiled is None:
        pytest.skip("only torchnative compiles in the background")
    background = engine._compiled.torchnative_compile["background"]
    rest = background.busy()  # the compile waits for requests, so it does not end while this is held
    rest.__enter__()
    assert not background.ready

    def let_it_end():
        nonlocal rest
        if rest is not None:
            rest, held = None, rest
            held.__exit__(None, None, None)
        assert background.wait(120) and background.ready, background.error

    engine.let_the_compile_end = let_it_end
    yield engine
    let_it_end()
    engine.close()


def test_a_prompt_longer_than_a_sliding_window_is_kept_before_the_graphs_are_there(gemma):
    """ Without this every question of a first start read the whole talk again. """
    window = gemma.model.config.get_text_config().sliding_window
    begin, one, two = words(gemma, window + 6 * PART, 1), words(gemma, 30, 2), words(gemma, 45, 3)
    want = ask(gemma, begin + " " + two)
    cold = bits(gemma)
    assert not gemma._compiled.torchnative_compile["background"].ready
    gemma._prefixes.clear()
    ask(gemma, begin + " " + one)
    held = []
    take = gemma._prefixes.take
    gemma._prefixes.take = lambda *a: held.append(take(*a)) or held[-1]
    assert ask(gemma, begin + " " + two) == want
    assert held[0][1] > window
    assert cold and all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(cold, bits(gemma)))


def test_the_graphs_go_on_from_what_was_read_before_them(gemma):
    """ The same bits as read by the graphs from the start, so the answer does not show when they came. """
    begin, one, two = words(gemma, gemma.model.config.get_text_config().sliding_window + 6 * PART, 1), words(gemma, 30, 2), words(gemma, 45, 3)
    ask(gemma, begin + " " + one)
    gemma.let_the_compile_end()
    after = ask(gemma, begin + " " + two)
    warm = bits(gemma)
    gemma._prefixes.clear()
    assert ask(gemma, begin + " " + two) == after
    assert warm and all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(warm, bits(gemma)))


def test_it_answers_like_a_cache_that_drops_what_leaves_the_window(gemma, monkeypatch):
    text = words(gemma, gemma.model.config.get_text_config().sliding_window + 6 * PART, 4)
    kept = ask(gemma, text)
    assert gemma._prefixes.memory_bytes > 0
    gemma._prefixes.clear()
    monkeypatch.setattr(gemma, "_has_room_for_whole", lambda length: False)
    assert ask(gemma, text) == kept
    assert gemma._prefixes.memory_bytes == 0


def test_it_needs_the_budget_and_the_free_memory(gemma, monkeypatch):
    from api.src.main import registry

    monkeypatch.setattr(registry, "available_memory", lambda: None)
    assert gemma._has_room_for_whole(1000)
    need = 1000 * gemma._position_bytes
    for free, room in ((need + prefix_cache.SPARE, True), (need + prefix_cache.SPARE - 1, False)):
        monkeypatch.setattr(registry, "available_memory", lambda: free)
        assert gemma._has_room_for_whole(1000) is room
    monkeypatch.setattr(registry, "available_memory", lambda: None)
    gemma._prefixes.budget = need - 1
    assert not gemma._has_room_for_whole(1000)


def test_low_memory_drops_the_prompts_also_of_a_model_that_answers(small):
    from api.src.main import inapp, registry

    reg = registry.Registry(loader=lambda hf_id: small, store=None, close=lambda engine: None)
    ask(small, words(small, 100, 1))
    with reg._cond:
        reg._residents["m"] = registry.Resident("m", small, None, active=1)
    assert small._prefixes.memory_bytes > 0
    assert inapp.release_memory(reg) is False
    assert small._prefixes.memory_bytes == 0


def test_a_phone_keeps_little_and_nothing_when_its_memory_is_short(pool, monkeypatch):
    from api.src.main import registry, settings

    for name in ("GEMSTONE_PREFIX_KV_MEMORY", "GEMSTONE_PREFIX_CACHES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(registry, "device_memory", lambda: 8_000_000_000)
    assert (settings.prefix_kv_memory(), settings.prefix_caches()) == (1_000_000_000, 4)
    monkeypatch.setattr(registry, "on_phone", lambda: True)
    assert (settings.prefix_kv_memory(), settings.prefix_caches()) == (256_000_000, 1)
    for available, kept in ((prefix_cache.PHONE_FLOOR - 1, 0), (prefix_cache.PHONE_FLOOR, 160)):
        monkeypatch.setattr(registry, "available_memory", lambda: available)
        pool.keep("a", list(range(20)), False, Cache(20))
        assert pool.memory_bytes == kept
    monkeypatch.setenv("GEMSTONE_PREFIX_KV_MEMORY", "0")
    monkeypatch.setenv("GEMSTONE_PREFIX_CACHES", "0")
    assert settings.prefix_kv_memory() == settings.prefix_caches() == 0


def test_a_model_with_a_sliding_window_answers_the_same_after_other_prompts(needs_gemma4, tmp_path, monkeypatch):
    """ Its cache may have lost what a cut would need. Then it is read whole, and the cache itself says so. """
    gemma = load(make_target(tmp_path / "model"), monkeypatch)
    begin, one, two = words(gemma, 100, 1), words(gemma, 30, 2), words(gemma, 45, 3)
    want = ask(gemma, begin + " " + two)
    gemma._prefixes.clear()
    ask(gemma, begin + " " + one)
    assert ask(gemma, begin + " " + two) == want


def test_unloading_forgets_the_prompts(small):
    ask(small, words(small, 100, 1))
    assert small._prefixes.memory_bytes > 0
    small.close()
    assert small._prefixes.memory_bytes == 0


# --- the pool -------------------------------------------------------------------------------------

class Layer:
    is_sliding = False

    def __init__(self, length):
        self.keys = self.values = torch.zeros(1, 1, length, 1)

    def get_seq_length(self):
        return self.keys.shape[2]


class Cache:
    """ Four bytes for each token's key and four for its value. """

    def __init__(self, length):
        self.layers = [Layer(length)]

    def get_seq_length(self):
        return self.layers[0].get_seq_length()

    def crop(self, by):
        self.layers[0].keys = self.layers[0].values = self.layers[0].keys[:, :, :by]


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(prefix_cache, "PART", 10)
    return PrefixCaches(budget=800)  # 100 tokens


def test_the_longest_common_beginning_in_whole_parts_is_taken(pool):
    pool.keep("a", list(range(20)), False, Cache(25))
    pool.keep("a", list(range(40)), False, Cache(45))
    cache, held = pool.take("a", [*range(37), 99, 99, 99, 99], False)
    assert held == 30 == cache_length(cache)
    assert pool.take("a", list(range(21)), False)[1] == 20
    assert pool.take("a", list(range(41)), False) == (None, 0)  # both are taken


def test_one_token_is_left_to_read(pool):
    pool.keep("a", list(range(20)), False, Cache(20))
    assert pool.take("a", list(range(20)), False)[1] == 10


def test_a_compiled_models_cache_is_not_for_the_uncompiled_one(pool):
    pool.keep("a", list(range(20)), True, Cache(20))
    assert pool.take("a", list(range(30)), False) == (None, 0)
    assert pool.take("a", list(range(30)), True)[1] == 20


def test_a_cache_that_can_only_be_continued_is_not_cut(pool, monkeypatch):
    monkeypatch.setattr(prefix_cache, "can_rewind", lambda cache, length: length == cache_length(cache))
    pool.keep("a", list(range(20)), False, Cache(25))
    assert pool.take("a", list(range(30)), False) == (None, 0)
    pool.keep("a", list(range(20)), False, Cache(20))
    assert pool.take("a", list(range(30)), False)[1] == 20


def test_the_oldest_go_when_the_memory_is_used_up(pool):
    for start in (0, 100, 200):
        pool.keep("a", list(range(start, start + 40)), False, Cache(40))
    assert pool.memory_bytes == 640
    assert pool.take("a", list(range(50)), False) == (None, 0)
    assert pool.take("a", list(range(200, 250)), False)[1] == 40


def test_one_that_is_too_large_keeps_its_beginning(pool):
    pool.keep("a", list(range(150)), False, Cache(155))
    assert pool.memory_bytes == 800
    assert pool.take("a", list(range(160)), False)[1] == 100


def test_no_budget_keeps_nothing():
    pool = PrefixCaches(budget=0)
    pool.keep("a", list(range(1024)), False, Cache(1024))
    assert pool.memory_bytes == 0


def test_a_client_is_known_by_its_key_and_the_key_is_not_stored():
    one, two = (security.owner_of({"authorization": f"Bearer {key}"}) for key in ("secret-1", "secret-2"))
    assert one != two and one != security.owner_of({}) and "secret" not in one
    assert one == security.owner_of({"authorization": "Bearer secret-1"})
