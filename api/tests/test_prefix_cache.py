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
from .test_gemma4_assistant import SHAPE, make_drafter, make_target, save_model
from .test_dflash import drafter_folder, target_folder  # noqa: F401 (fixtures)

PART = 16


def small_llama(folder):
    from transformers import LlamaConfig, LlamaForCausalLM
    from .test_gemma4_assistant import VOCABULARY

    torch.manual_seed(3)
    return save_model(LlamaForCausalLM(LlamaConfig(
        vocab_size=VOCABULARY, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=2048, initializer_range=0.5)), folder)


def load(folder, monkeypatch, compiled=False, **more):
    monkeypatch.setattr(prefix_cache, "PART", PART)
    monkeypatch.setattr(engine_module, "PART", PART)
    engine = engine_module.Engine(folder, dtype=torch.float32, batching=False, compiled=compiled,
                                  chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}", **more)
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


def branch(pool):
    """ The parts of the prompt that was used last. """
    node = max((one for one in pool._nodes() if not one.children), key=lambda one: one.used)
    found = []
    while node.parent is not None:
        found.append(node)
        node = node.parent
    return found[::-1]


def bits(engine):
    return [tuple(tensor.clone() for tensor in of) for node in branch(engine._prefixes) for of in node.part if of is not None]


def same_bits(one, two):
    return bool(one) and len(one) == len(two) and all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(one, two))


def test_the_answer_and_its_bits_are_those_of_an_empty_cache(small):
    begin, one, two = words(small, 100, 1), words(small, 30, 2), words(small, 45, 3)
    want = ask(small, begin + ' ' + two)
    cold, read_cold = bits(small), sum(small.read)
    small._prefixes.clear()

    ask(small, begin + ' ' + one)
    got = ask(small, begin + ' ' + two)

    assert got == want
    assert sum(small.read) <= read_cold - 5 * PART
    assert same_bits(cold, bits(small))


def test_a_sampled_answer_is_the_same_too(small):
    begin, end = words(small, 100, 1), words(small, 20, 2)
    settings = dict(temperature=0.9, top_p=0.95, seed=7, max_new_tokens=12)
    want = ask(small, begin + ' ' + end, **settings)
    small._prefixes.clear()
    ask(small, begin)
    assert ask(small, begin + ' ' + end, **settings) == want
    assert ask(small, begin + ' ' + end, **settings) == want  # the very same prompt again


@pytest.fixture(params=[False, True], ids=["uncompiled", "compiled"])
def drafting(request, tmp_path, monkeypatch):
    """ Loads an engine with a drafter: `own` is Gemma 4's, which reads the target's keys and values. """
    engines = []

    def made(own):
        if own:
            request.getfixturevalue("needs_gemma4")
            if not request.param:  # a growing cache keeps a prompt only within the sliding window
                monkeypatch.setitem(SHAPE, "sliding_window", 400)
        # Uncompiled, a model whose layers share keys and values is not read in parts.
        folder = make_target(tmp_path / "model", shared=2 if request.param else 0) if own else small_llama(tmp_path / "model")
        drafter = make_drafter(tmp_path / "drafter") if own else small_llama(tmp_path / "drafter")
        engines.append(load(folder, monkeypatch, request.param, assistant_model=str(drafter), num_assistant_tokens=3))
        if request.param:
            if not engines[0]._compiled_drafts:
                pytest.skip("only torchnative compiles the drafting in the background")
            assert engines[0]._compiled.torchnative_compile["background"].wait(240)
        engine, engine.taken = engines[0], []
        take = engine._prefixes.take

        def noted(*args):
            cache, held = take(*args)
            engine.taken.append(held)
            return cache, held

        monkeypatch.setattr(engine._prefixes, "take", noted)
        return engine

    yield made
    for engine in engines:
        engine.close()


@pytest.mark.parametrize("own", [False, True], ids=["llama", "gemma"])
def test_a_drafting_request_goes_on_from_a_kept_prompt(drafting, own):
    engine = drafting(own)
    if not engine._reads_in_parts():
        pytest.skip("upstream's preallocated cache of a sliding window cannot be rewound, so nothing is kept")
    begin = words(engine, 160, 1)
    talks = [begin + " " + words(engine, 20, seed) for seed in (2, 3)]
    want = []
    for talk in talks:
        engine._prefixes.clear()
        plain, kept = ask(engine, talk), bits(engine)
        engine._prefixes.clear()
        assert ask(engine, talk, draft=True) == plain
        assert same_bits(kept, bits(engine))  # with or without the drafter, and so of use to both
        want.append((plain, kept))
    for first, second in ((True, True), (True, False), (False, True)):
        engine._prefixes.clear()
        for talk, draft, (answer, kept) in zip(talks, (first, second), want):
            assert ask(engine, talk, draft=draft) == answer
            assert same_bits(kept, bits(engine))
        assert engine.taken[-2] == 0 and engine.taken[-1] >= PART


def test_a_reply_that_stops_drafting_keeps_its_prompt(drafting, monkeypatch):
    engine = drafting(False)
    talk = words(engine, 100, 1)
    want = ask(engine, talk)
    cold = bits(engine)
    engine._prefixes.clear()
    engine.speculation = "auto"
    monkeypatch.setattr(engine._speeds, "drafting_is_next", lambda: True)
    stopped = []

    def gives_up(pace, length):  # after its first block
        if not pace.gave_up:
            stopped.append(length)
            pace.gave_up = True
            return True
        return False

    monkeypatch.setattr(engine_module._Pace, "gives_up", gives_up)
    for _ in range(2):
        assert ask(engine, talk) == want
        assert same_bits(cold, bits(engine))
    assert len(stopped) == 2 and engine.taken[-1] >= 5 * PART


def test_a_block_diffusion_drafter_reads_the_whole_prompt(target_folder, drafter_folder, monkeypatch):  # noqa: F811
    """ It drafts from what the target made of every token, which is not kept. """
    engine = load(target_folder, monkeypatch, assistant_model=drafter_folder)
    talk = words(engine, 60, 1)
    want = ask(engine, talk)
    for _ in range(2):
        assert ask(engine, talk, draft=True) == want
        assert engine.read[0] > 3 * PART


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
    small._prefixes = PrefixCaches(budget=0)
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
    assert same_bits(cold, bits(gemma))


@pytest.fixture(params=["llama", "gemma"])
def compiled(request, tmp_path, monkeypatch):
    if request.param == "gemma":
        request.getfixturevalue("needs_gemma4")
    folder = make_target(tmp_path / "model") if request.param == "gemma" else small_llama(tmp_path / "model")
    engine = load(folder, monkeypatch, compiled=True)
    if engine._compiled is None:
        pytest.skip("only torchnative compiles in the background")
    assert engine._compiled.torchnative_compile["background"].wait(120)
    yield engine
    engine.close()


def branches(engine):
    """ Two talks that begin the same, in turns; each answer and each bit is that of an empty cache. """
    begin = words(engine, 160, 1)
    talks = [begin + " " + words(engine, 50, seed) for seed in (2, 3)]
    talks += [talk + " " + words(engine, 30, 4) for talk in talks] + [talks[0] + " " + words(engine, 150, 5)]
    want = []
    for talk in talks:
        engine._prefixes.clear()
        want.append((ask(engine, talk), bits(engine)))
    engine._prefixes.clear()
    held, take = [], engine._prefixes.take
    engine._prefixes.take = lambda *a: held.append(take(*a)) or held[-1]
    for index, talk in enumerate(talks):
        assert ask(engine, talk) == want[index][0]
        assert held[-1][1] >= (160 - PART if index else 0)
        assert same_bits(want[index][1], bits(engine))


def test_talks_that_branch_hold_the_bits_of_an_empty_cache(small):
    branches(small)


def test_compiled_talks_that_branch_hold_the_bits_of_an_empty_cache(compiled):
    branches(compiled)


def test_the_graphs_go_on_from_what_was_read_before_them(gemma):
    """ The same bits as read by the graphs from the start, so the answer does not show when they came. """
    begin, one, two = words(gemma, gemma.model.config.get_text_config().sliding_window + 6 * PART, 1), words(gemma, 30, 2), words(gemma, 45, 3)
    ask(gemma, begin + " " + one)
    gemma.let_the_compile_end()
    after = ask(gemma, begin + " " + two)
    warm = bits(gemma)
    gemma._prefixes.clear()
    assert ask(gemma, begin + " " + two) == after
    assert same_bits(warm, bits(gemma))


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
    assert settings.prefix_kv_memory() == 1_000_000_000
    monkeypatch.setattr(registry, "on_phone", lambda: True)
    assert settings.prefix_kv_memory() == 256_000_000
    for available, kept in ((prefix_cache.PHONE_FLOOR - 1, 0), (prefix_cache.PHONE_FLOOR, 160)):
        monkeypatch.setattr(registry, "available_memory", lambda: available)
        pool.keep("a", list(range(20)), False, filled(range(20)))
        assert pool.memory_bytes == kept
    for name in ("GEMSTONE_PREFIX_KV_MEMORY", "GEMSTONE_PREFIX_CACHES"):
        with monkeypatch.context() as env:
            env.setenv(name, "0")
            assert settings.prefix_kv_memory() == 0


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

def new(room=0):
    from transformers.cache_utils import DynamicCache

    return DynamicCache()


def filled(token_ids, cache=None):
    """ A cache whose keys are the tokens, and its values their negatives: 4 bytes each. """
    cache = new() if cache is None else cache
    keys = torch.tensor(list(token_ids), dtype=torch.float32)[None, None, :, None]
    if keys.numel():
        cache.update(keys, -keys, 0)
    return cache


def holds(cache):
    keys, values = cache.layers[0].keys[0, 0, :, 0].tolist(), cache.layers[0].values[0, 0, :, 0].tolist()
    assert values == [-key for key in keys]
    return keys


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(prefix_cache, "PART", 10)
    return PrefixCaches(budget=800)  # 100 tokens


@pytest.fixture
def roomy(pool):
    pool.budget = 8000
    return pool


def kept(pool, token_ids, owner="a"):
    """ How many of them are there. """
    return 10 * len(pool._path(pool._roots.get((owner, False)), list(token_ids), len(token_ids)))


class Talk:
    """ One request as the engine makes it: it takes what is there, reads the rest and keeps it. """

    def __init__(self, pool, token_ids, owner="a", compiled=False):
        self.pool, self.token_ids, self.key = pool, list(token_ids), (owner, compiled)
        self.cache, self.held = pool.take(owner, self.token_ids, compiled, new)
        self.taken = self.cache
        assert self.held == 0 or holds(self.cache) == self.token_ids[:self.held]

    def end(self, answer=()):
        self.cache = filled([*self.token_ids[self.held:], *answer], self.cache)
        assert holds(self.cache) == [*self.token_ids, *answer]  # nobody else wrote into it
        owner, compiled = self.key
        self.pool.keep(owner, self.token_ids[:len(self.token_ids) // 10 * 10], compiled, self.cache, self.taken)
        return self.held


def talk(pool, token_ids, answer=(), **more):
    """ How many tokens it did not have to read. """
    return Talk(pool, token_ids, **more).end(answer)


COMMON = list(range(40))
A, B, C = ([*COMMON, *range(start, start + 25)] for start in (100, 200, 300))


def test_the_longest_common_beginning_in_whole_parts_is_taken(pool):
    talk(pool, range(25), [7, 7, 7])
    talk(pool, range(45))
    assert Talk(pool, [*range(37), 99, 99, 99, 99]).held == 30
    assert Talk(pool, range(21)).held == 20
    assert Talk(pool, range(41)).held == 40  # what two others took is still there


def test_one_token_is_left_to_read(pool):
    talk(pool, range(20))
    assert Talk(pool, range(20)).held == 10


def test_a_compiled_models_cache_is_not_for_the_uncompiled_one(pool):
    talk(pool, range(20), compiled=True)
    assert Talk(pool, range(30)).held == 0
    assert Talk(pool, range(30), owner="b", compiled=True).held == 0
    assert Talk(pool, range(30), compiled=True).held == 20


def test_talks_with_the_same_instructions_keep_them_once(roomy):
    assert [talk(roomy, one) for one in (A, B, C)] == [0, 40, 40]
    assert len(roomy._nodes()) == 4 + 3 * 2
    assert roomy.memory_bytes == 8 * 10 * 10 + 8 * 5  # the last one's tokens that are no whole part lie in its cache
    assert [talk(roomy, [*one, *range(900, 905)]) for one in (A, B, C)] == [60, 60, 60]


def test_a_talk_that_branches_in_the_middle_leaves_the_other_one_whole(pool):
    talk(pool, A, [1, 2, 3])
    other = [*A[:53], *range(500, 515)]
    assert talk(pool, other, [4, 5]) == 50
    assert talk(pool, [*A, 1, 2, 3, *range(600, 610)]) == 60
    assert talk(pool, [*other, 4, 5, 6]) == 60


def test_a_talk_that_goes_on_copies_nothing(roomy):
    first = Talk(roomy, A)
    first.end([1, 2, 3])
    second = Talk(roomy, [*A, 1, 2, 3, *range(70, 90)])
    assert second.cache is first.cache and second.held == 60
    second.end()
    talk(roomy, range(700, 715))  # a small question beside it
    third = Talk(roomy, [*second.token_ids, 5])
    assert third.cache is first.cache and third.held == 80


def test_two_requests_at_once_have_the_same_beginning(roomy):
    talk(roomy, A)
    one, two = Talk(roomy, [*A, 1, 2]), Talk(roomy, B)
    assert (one.held, two.held) == (60, 40) and one.cache is not two.cache
    three = Talk(roomy, A)
    for request in (two, one, three):
        request.end([8, 9])
    assert len(roomy._nodes()) == 4 + 2 * 2
    assert [talk(roomy, [*one, 3]) for one in (A, B)] == [60, 60]


def test_a_larger_copy_replaces_the_cache_that_was_taken(pool):
    talk(pool, A)
    talk(pool, B)
    request = Talk(pool, [*A, 1, 2, 3, 4, 5])
    request.cache = filled(holds(request.cache))
    request.end()
    assert talk(pool, [*request.token_ids, 6]) == 70 and talk(pool, [*B, 1]) == 60
    assert len(pool._wholes) == 1


def test_what_a_request_broke_is_forgotten(pool):
    talk(pool, A)
    talk(pool, B)
    request = Talk(pool, [*A, 1])
    pool.drop(request.taken)
    assert pool.memory_bytes == 0 and Talk(pool, [*B, 1]).held == 0


def test_a_cache_that_dropped_tokens_is_refused(pool):
    cache = filled(range(20))
    cache.layers[0].get_seq_length = lambda: 25  # as one with a sliding window says it
    pool.keep("a", list(range(20)), False, cache)
    assert pool.memory_bytes == 0


def test_the_ends_used_longest_ago_make_room(pool):
    talk(pool, A[:60])
    talk(pool, B[:60])  # 80 tokens
    talk(pool, [*A[:60], 1])
    talk(pool, C[:60])
    assert pool.memory_bytes <= 800
    assert [kept(pool, one[:60]) for one in (A, B, C)] == [60, 60, 60]
    talk(pool, range(700, 730))  # 30 more: B's two parts and one of A's
    assert pool.memory_bytes == 800
    assert [kept(pool, one[:60]) for one in (A, B, C)] == [50, 40, 60]


def test_what_was_used_last_stays(pool):
    for one in (A, B, A, C):
        talk(pool, one[:60])
    talk(pool, range(700, 720))
    assert [kept(pool, one[:60]) for one in (C, A, B)] == [60, 60, 40]


def test_nothing_in_use_makes_room(pool):
    talk(pool, A[:60])
    request = Talk(pool, [*A[:60], 1])
    pool.budget = 300
    talk(pool, range(700, 780))
    assert kept(pool, A[:60]) == 60 and kept(pool, range(700, 780)) == 0
    request.end()
    assert pool.memory_bytes <= 300 and kept(pool, A[:60]) == 30


def test_one_that_is_too_large_keeps_its_beginning(pool):
    talk(pool, range(150), [1, 2, 3, 4, 5])
    assert pool.memory_bytes == 800
    assert Talk(pool, range(160)).held == 100


def test_no_order_of_requests_changes_what_a_cache_holds(pool):
    """ `Talk` compares every token. Random talks that grow, branch, overlap in time and are forgotten. """
    import random

    for seed in range(300):
        chance = random.Random(seed)
        pool = PrefixCaches(budget=chance.choice((300, 800, 3000)))
        talks, open_ones = [[1]], []
        for _ in range(40):
            what = chance.random()
            if what < 0.5:
                begin = chance.choice(talks)
                begin = begin[:chance.randint(0, len(begin))] if chance.random() < 0.4 else begin
                token_ids = [*begin, *(chance.randint(0, 3) for _ in range(chance.randint(1, 35)))]
                talks.append(token_ids)
                open_ones.append(Talk(pool, token_ids, owner=chance.choice("aab")))
            elif open_ones and what < 0.9:
                open_ones.pop(chance.randrange(len(open_ones))).end([5] * chance.randint(0, 9))
            elif open_ones and what < 0.95:
                pool.drop(open_ones.pop().taken)
            elif what > 0.99:
                pool.clear()
            for whole in pool._wholes:
                assert all(node.whole is whole for node in whole.nodes) and (whole.nodes or whole.lent)
            for node in pool._nodes():
                assert node.part[0][0][0, 0, :, 0].tolist() == list(node.token_ids)
                assert (node.own is None) == (node.whole is not None) and (node.whole is None or node in node.whole.nodes)
        for request in open_ones:
            request.end()
        assert pool.memory_bytes <= pool.budget


def test_no_budget_keeps_nothing():
    pool = PrefixCaches(budget=0)
    pool.keep("a", list(range(1024)), False, filled(range(1024)))
    assert pool.memory_bytes == 0


@pytest.mark.parametrize("before, after", [("float32", "float32"), ("float16", "float16"), ("float32", "float16")])
def test_parts_go_into_a_preallocated_cache_as_they_are(tmp_path, before, after):
    from transformers.cache_utils import StaticCache
    from api.src.main import kv_cache

    half = kv_cache._half_layer()
    if half is None and "float16" in (before, after):
        pytest.skip("this torch keeps no keys in float16")
    from transformers import AutoConfig

    def empty():
        cache = StaticCache(config=AutoConfig.from_pretrained(small_llama(tmp_path / "model")), max_cache_len=64)
        cache.layers = [half(64) for _ in cache.layers] if half is not None else cache.layers
        return cache

    def part(length, dtype):
        make = lambda: torch.randn(1, 1, length, 16).to(getattr(torch, dtype))
        return [(make(), make()) for _ in range(2)]

    parts, cache = [part(16, before), part(16, after), part(8, after)], empty()
    kv_cache.append_parts(cache, parts[:2])
    kv_cache.append_parts(cache, parts[2:])
    assert cache_length(cache) == 40
    at = 0
    for one in parts:
        end = at + one[0][0].shape[2]
        for (keys, values), (k, v) in zip(kv_cache.part_of(cache, at, end), one):
            assert keys.dtype == getattr(torch, after)
            assert torch.equal(keys, k.to(keys.dtype)) and torch.equal(values, v.to(values.dtype))
        at = end


def test_a_client_is_known_by_its_key_and_the_key_is_not_stored():
    one, two = (security.owner_of({"authorization": f"Bearer {key}"}) for key in ("secret-1", "secret-2"))
    assert one != two and one != security.owner_of({}) and "secret" not in one
    assert one == security.owner_of({"authorization": "Bearer secret-1"})
