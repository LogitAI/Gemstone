"""
The per-request sampler's uniform draws (SPEC S1.12) come from the request's own seed and need no
torch RNG, so seeded sampling works on substrates without torch.Generator (torchnative #30).
"""
import pytest

from api.src.main import engine as engine_module


def test_draws_are_reproducible_per_seed_and_need_no_torch_generator(monkeypatch):
    import torch

    def refuse(*args, **kwargs):
        raise NotImplementedError("torch.Generator is not available on this substrate")

    monkeypatch.setattr(torch, "Generator", refuse)
    state = engine_module._SamplerState()

    first = [state.draw("a", 7, i) for i in range(100)]
    again = [state.draw("b", 7, i) for i in reversed(range(100))][::-1]
    other = [state.draw("c", 11, i) for i in range(100)]

    assert first == again  # same seed, same draw at the same token index, in any order of access
    assert first != other
    assert all(0.0 <= u < 1.0 for u in first)


def test_forgetting_a_request_drops_its_stream():
    state = engine_module._SamplerState()
    state.draw("a", 7, 0)
    state.forget("a")

    assert "a" not in state._draws


def test_request_ids_are_unique_across_threads():
    # The sampler state is keyed by request id, so two batched requests must never share one (#180,
    # docs/serving/free-threading.md FT2). The GIL build cannot show the race; 3.15t can.
    import threading

    ids, start = [], threading.Barrier(16)

    def take():
        start.wait()
        mine = [engine_module._next_request_id() for _ in range(2000)]
        ids.extend(mine)

    threads = [threading.Thread(target=take) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ids) == 16 * 2000 and len(set(ids)) == len(ids)


def test_typical_p_filter_matches_transformers():
    # The exclusive path filters typical_p itself (#182); it must keep the same tokens as
    # transformers' TypicalLogitsWarper, the filter `generate` applied before.
    import torch
    from transformers.generation.logits_process import TypicalLogitsWarper

    torch.manual_seed(3)
    scores = torch.randn(2, 64) * 3
    for mass in (0.2, 0.5, 0.9):
        expected = TypicalLogitsWarper(mass)(None, scores.clone())
        actual = engine_module._typical_p(scores.clone(), torch.full((2, 1), mass))
        assert torch.equal(torch.isinf(actual), torch.isinf(expected)), mass


# --------------------------------------------------------------------------------------------- #
# #74: a filter whose argument is neutral for every row is an identity and is skipped, and the
# top_k threshold comes from a partial selection. Neither may change a token.
# --------------------------------------------------------------------------------------------- #

class _State:
    def __init__(self, request_id, kwargs):
        self.request_id = request_id
        self.logit_processor_kwargs = kwargs
        self.initial_tokens = [1, 2, 3]

    def generated_len(self):
        return 0


class _Request:
    def __init__(self, request_id, kwargs):
        self.state = _State(request_id, kwargs)


def _requests(*kwargs_per_row):
    return [_Request(f"test-74-{i}", dict(kwargs)) for i, kwargs in enumerate(kwargs_per_row)]


def _scores(rows=3, vocab=64):
    """ Scores with ties and already-filtered tokens, where a filter that is not an identity shows. """
    import torch

    torch.manual_seed(5)
    scores = torch.randn(rows, vocab) * 4
    scores[0, :8] = scores[0, 8]
    if rows > 1:
        scores[1, :16] = float("-inf")
    return scores


def test_a_neutral_argument_makes_each_filter_an_identity():
    # The invariant behind the skip: at its neutral value every filter returns the scores unchanged,
    # ties and -inf included, so skipping it cannot change a token.
    import torch

    scores = _scores()

    def rows(value, dtype=torch.float32):
        return torch.full((scores.size(0), 1), value, dtype=dtype)

    neutral = engine_module._NEUTRAL
    assert neutral["temperature"](1.0) and not neutral["temperature"](0.7)
    assert neutral["top_k"](0) and not neutral["top_k"](40)
    assert neutral["top_p"](1.0) and not neutral["top_p"](0.95)
    assert neutral["min_p"](0.0) and not neutral["min_p"](0.05)
    assert neutral["seed"](-1) and not neutral["seed"](0)
    assert torch.equal(engine_module._temperature(scores, rows(1.0)), scores)
    assert torch.equal(engine_module._top_k(scores, rows(0, torch.int64)), scores)
    assert torch.equal(engine_module._top_p(scores, rows(1.0)), scores)
    assert torch.equal(engine_module._min_p(scores, rows(0.0)), scores)
    assert torch.equal(engine_module._draw(scores, rows(-1.0)), scores)


def test_batch_filters_skip_a_batch_that_is_neutral_for_them():
    # Red before #74: every filter returned a new tensor computed over the whole vocabulary.
    scores = _scores(rows=2)
    requests = _requests(engine_module._GREEDY, engine_module._GREEDY)

    for cls in engine_module._SAMPLERS:
        processor = cls()
        arg = processor.prepare_tensor_args(requests)

        assert processor.neutral, cls.__name__
        assert processor(scores, arg) is scores, cls.__name__


def test_batch_filters_apply_when_one_row_is_not_neutral():
    import torch

    scores = _scores(rows=2)
    sampled = dict(temperature=0.5, top_k=4, top_p=0.9, min_p=0.1, seed=3)
    requests = _requests(engine_module._GREEDY, sampled)
    try:
        uniform = engine_module._SAMPLER_STATE.draw("test-74-1", 3, 0)
        expected = {
            "Temperature": engine_module._temperature(scores, torch.tensor([[1.0], [0.5]])),
            "TopK": engine_module._top_k(scores, torch.tensor([[0], [4]])),
            "TopP": engine_module._top_p(scores, torch.tensor([[1.0], [0.9]])),
            "MinP": engine_module._min_p(scores, torch.tensor([[0.0], [0.1]])),
            "Draw": engine_module._draw(scores, torch.tensor([[-1.0], [uniform]])),
        }
        for cls in engine_module._SAMPLERS:
            processor = cls()
            arg = processor.prepare_tensor_args(requests)

            assert not processor.neutral, cls.__name__
            actual = processor(scores, arg)
            assert actual is not scores, cls.__name__
            assert torch.equal(actual, expected[cls.__name__]), cls.__name__
    finally:
        engine_module._SAMPLER_STATE.forget("test-74-1")


def test_top_k_threshold_from_a_partial_selection_equals_the_full_sort(monkeypatch):
    # Red before #74: `_top_k` took no `largest` and always sorted the whole row.
    import torch

    scores = _scores(rows=4, vocab=100)
    k = torch.tensor([[5], [1], [40], [7]])
    full_sort = torch.sort(scores, dim=-1, descending=True)[0]
    expected = scores.masked_fill(scores < full_sort.gather(-1, k - 1), float("-inf"))

    def no_sort(*args, **kwargs):
        raise AssertionError("the whole row was sorted")

    monkeypatch.setattr(torch, "sort", no_sort)
    assert torch.equal(engine_module._top_k(scores, k, 40), expected)
    monkeypatch.undo()

    # A row that is off (0) needs the whole row: the sort path stays, with the same result.
    off = torch.tensor([[5], [0], [40], [7]])
    expected_off = scores.masked_fill(scores < full_sort.gather(-1, off.clamp(min=1) - 1), float("-inf"))
    expected_off[1] = scores[1]
    assert torch.equal(engine_module._top_k(scores, off, 0), expected_off)
    assert torch.equal(engine_module._top_k(scores, off), expected_off)


def test_the_exclusive_sampler_skips_its_neutral_filters(monkeypatch):
    # Red before #74: the exclusive sampler ran every filter whatever its argument.
    import torch

    def not_called(*args, **kwargs):
        raise AssertionError("a neutral filter ran")

    scores = _scores(rows=1)
    input_ids = torch.zeros(1, 3, dtype=torch.long)
    sampler = engine_module._ExclusiveSampler(
        temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, typical_p=1.0, seed=7, prompt_length=3,
    )
    expected = engine_module._draw(scores, torch.full((1, 1), sampler.uniform(0)))
    for name in ("_temperature", "_top_k", "_top_p", "_min_p", "_typical_p"):
        monkeypatch.setattr(engine_module, name, not_called)

    assert torch.equal(sampler(input_ids, scores), expected)
    monkeypatch.undo()

    # Filters that are not neutral still run, in the batch's order.
    sampler = engine_module._ExclusiveSampler(
        temperature=0.5, top_k=4, top_p=0.9, min_p=0.1, typical_p=1.0, seed=7, prompt_length=3,
    )
    filtered = engine_module._temperature(scores, torch.full((1, 1), 0.5))
    filtered = engine_module._top_k(filtered, torch.full((1, 1), 4, dtype=torch.int64))
    filtered = engine_module._top_p(filtered, torch.full((1, 1), 0.9))
    filtered = engine_module._min_p(filtered, torch.full((1, 1), 0.1))
    expected = engine_module._draw(filtered, torch.full((1, 1), sampler.uniform(0)))

    assert torch.equal(sampler(input_ids, scores), expected)


# --------------------------------------------------------------------------------------------- #
# `_sample` runs the filters and the draw on the leading candidates only. The reference is the
# filters in turn on the whole row, and the token may differ from it only where a probability sum
# is within float rounding of what it is compared with.
# --------------------------------------------------------------------------------------------- #

_SETTINGS = [
    dict(temperature=0.7, top_k=40, top_p=0.95, min_p=0.0),
    dict(temperature=1.0, top_k=1, top_p=1.0, min_p=0.0),
    dict(temperature=1.3, top_k=200, top_p=1.0, min_p=0.02),
    dict(temperature=0.8, top_k=0, top_p=0.9, min_p=0.0),
    dict(temperature=1.0, top_k=0, top_p=0.999, min_p=0.0),
    dict(temperature=1.5, top_k=0, top_p=1.0, min_p=0.05),
    dict(temperature=0.6, top_k=20, top_p=0.95, min_p=0.01),
    dict(temperature=1.0, top_k=10**9, top_p=0.5, min_p=0.0),
]


def _in_turn(scores, u, temperature, top_k, top_p, min_p):
    import torch

    def arg(value, dtype=torch.float32):
        return torch.full((scores.size(0), 1), value, dtype=dtype)

    scores = engine_module._temperature(scores, arg(temperature))
    scores = engine_module._top_k(scores, arg(top_k, torch.int64))
    scores = engine_module._top_p(scores, arg(top_p))
    return engine_module._draw(engine_module._min_p(scores, arg(min_p)), u)


def _exact(row, u, order, temperature, top_k, top_p, min_p):
    """
    The token in float64 with the tokens ranked as `order` starts (it says which of equal tokens
    comes first), and how close, in probability, the draw comes to another answer.
    """
    import torch

    row = row.double() / temperature
    if 0 < top_k < row.numel():
        row = row.masked_fill(row < torch.topk(row, top_k)[0][-1], float("-inf"))
    rest = torch.ones_like(row, dtype=torch.bool)
    rest[order] = False
    others = torch.arange(row.numel())[rest]
    order = torch.cat([order, others[torch.sort(row[others], descending=True, stable=True)[1]]])
    p = row.softmax(-1)[order]
    assert bool((p[1:] <= p[:-1]).all())
    before = p.cumsum(-1) - p
    near = [(before[1:] - top_p).abs().min()] if top_p < 1 else []
    keep = (before < top_p) | (top_p >= 1)
    keep[0] = True
    if min_p > 0:
        near.append((p / p[0] - min_p).abs()[keep].min())
    keep = keep & (p >= min_p * p[0])
    cdf = torch.zeros_like(p).scatter(0, order, p * keep).cumsum(-1)
    near.append((cdf / cdf[-1] - u).abs().min())
    return int((cdf <= u * cdf[-1]).sum()), float(min(near))


def _logits(kind, vocab, seed):
    """ Peaked as a model's, nearly flat, and with many equal values (half precision's grid). """
    import torch

    torch.manual_seed(seed)
    noise = torch.randn(1, vocab)
    if kind == "peaked":
        return noise * 2.5 + 12.0 * (torch.rand(1, vocab) < 0.0005) * torch.rand(1, vocab)
    if kind == "flat":
        return noise * 0.05
    return (noise * 2.5 * 8).round() / 8


@pytest.mark.parametrize("kind", ["peaked", "flat", "ties"])
def test_the_candidates_give_the_token_the_filters_give_in_turn(kind, monkeypatch):
    import random

    import torch

    real, ranked = torch.topk, []

    def topk(*args, **kwargs):
        ranked.append(real(*args, **kwargs))
        return ranked[-1]

    draws = random.Random(1)
    for seed in range(6):
        scores = _logits(kind, 20000, seed)
        for settings in _SETTINGS:
            for _ in range(4):
                sampler = engine_module._ExclusiveSampler(**settings, typical_p=1.0, seed=0, prompt_length=0)
                sampler.draws = [draws.random()]
                with monkeypatch.context() as patch:
                    patch.setattr(torch, "topk", topk)
                    got = sampler(torch.zeros(1, 0, dtype=torch.long), scores)
                assert int(torch.isfinite(got).sum()) == 1
                got = int(got.argmax())
                exact, margin = _exact(scores[0], sampler.draws[0], ranked[-1][1][0], **settings)
                # 1e-6 is a few units in the last place of a float32 sum near 1.
                assert got == exact or margin < 1e-6, (kind, seed, settings, sampler.draws, margin)
                # Which of equal tokens top_p drops at its edge is the sort's own order, before and
                # now. Without such ties the filters in turn give the same token; their sum over the
                # whole vocabulary rounds more.
                if kind != "ties" or settings["top_p"] >= 1:
                    want = _in_turn(scores, torch.full((1, 1), sampler.draws[0]), **settings)
                    assert got == int(want.argmax()) or margin < 2e-5, (kind, seed, settings, sampler.draws, margin)


def test_the_vocabulary_is_not_sorted_when_a_few_tokens_hold_the_probability(monkeypatch):
    import torch

    scores, real, sizes = _logits("peaked", 150000, 0), torch.topk, []
    scores[0, 77] = 30.0

    def topk(values, k, **kwargs):
        sizes.append(k)
        return real(values, k, **kwargs)

    sort = torch.sort

    def small_sort(values, *args, **kwargs):
        assert values.size(-1) <= 512, "the whole row was sorted"
        return sort(values, *args, **kwargs)

    monkeypatch.setattr(torch, "topk", topk)
    monkeypatch.setattr(torch, "sort", small_sort)
    for settings in (dict(top_k=40, top_p=0.95), dict(top_k=0, top_p=0.95)):
        sampler = engine_module._ExclusiveSampler(
            temperature=0.7, min_p=0.0, typical_p=1.0, seed=3, prompt_length=0, **settings,
        )
        sampler(torch.zeros(1, 0, dtype=torch.long), scores)
    assert sizes == [41, 64]


def test_every_token_that_ties_with_the_kth_is_kept_and_counted():
    # 300 tokens share the largest score: top_k=2 keeps all of them (as `_top_k`), so top_p=0.5 cuts
    # at 150 and not at the few candidates taken first.
    import torch

    scores = torch.zeros(1, 5000)
    scores[0, 1000:1300] = 5.0
    tokens = set()
    for n in range(400):
        sampler = engine_module._ExclusiveSampler(
            temperature=1.0, top_k=2, top_p=0.5, min_p=0.0, typical_p=1.0, seed=n, prompt_length=0,
        )
        tokens.add(int(sampler(torch.zeros(1, 0, dtype=torch.long), scores).argmax()))
    assert tokens <= set(range(1000, 1300))
    assert 100 < len(tokens) <= 151


@pytest.mark.parametrize("together", [True, False])
def test_the_batch_and_the_exclusive_path_draw_the_same_tokens(together):
    # Rows with different settings, a greedy row among them; without `together`, a row that has no
    # filter makes the batch run its filters in turn.
    import torch

    rows = [engine_module._GREEDY] + [dict(s, top_k=min(s["top_k"], 2**31 - 1), seed=11 + i) for i, s in enumerate(_SETTINGS)]
    if not together:
        rows.append(dict(temperature=0.9, top_k=0, top_p=1.0, min_p=0.0, seed=5))
    scores = torch.cat([_logits("peaked", 20000, 40 + i) for i in range(len(rows))])
    requests = _requests(*rows)
    for request in requests:
        request.has_new_token = True
    batch = engine_module._sampling_processors()
    storage = torch.empty(batch.tensors_required, len(rows) + 3, dtype=torch.int32)
    batch.fill_defaults(storage)
    try:
        batch.prepare_tensor_args(requests, storage)
        assert list(batch.logits_processor)[-1].together is together
        got = batch(None, scores, storage)
    finally:
        for request in requests:
            engine_module._SAMPLER_STATE.forget(request.state.request_id)
    assert torch.equal(got[0], scores[0]), "a greedy row is returned as it was"
    for i, settings in list(enumerate(rows))[1:]:
        settings = dict(settings)
        sampler = engine_module._ExclusiveSampler(**settings, typical_p=1.0, prompt_length=0)
        alone = sampler(torch.zeros(1, 0, dtype=torch.long), scores[i : i + 1])
        assert int(got[i].argmax()) == int(alone.argmax()), settings
        assert int(torch.isfinite(got[i]).sum()) == 1
