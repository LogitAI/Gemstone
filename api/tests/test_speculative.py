"""
Speculative decoding (SPEC S1.18, #307): a drafter may change how fast a reply comes, never the reply.

The drafters are made from the test model itself: its first layers (sometimes right), the whole model
(always right) and a model with random weights (practically never right).
"""
import pytest

from api.src.main import engine as engine_module
from api.src.main.settings import SessionKVCache
from api.tests.conftest import ALLOW_DOWNLOAD, CHAT_TEMPLATE, TEST_DEVICE, TEST_MODEL, is_torchnative


PROMPTS = [
    "The capital of France is",
    "Count from one to twenty: one, two, three,",
    "def fibonacci(n):",
    "Write one sentence about the sea.",
]
REQUESTS = {
    "greedy": dict(temperature=0),
    "seeded": dict(temperature=0.8, top_p=0.95, top_k=40, seed=7),
    "typical": dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, typical_p=0.9, seed=11),
    "penalty": dict(temperature=0.7, repeat_penalty=1.2, seed=3),
}
NEAR_TIE = 1e-4  # logits and probabilities of the float32 test model agree far better than this


@pytest.fixture(scope="module", params=["first_layers", "itself", "random"])
def drafting_engine(request, engine, tmp_path_factory):
    """ The session's engine with a drafter, which is loaded from disk the way a real one is. """
    import torch
    from safetensors.numpy import save_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    name = TEST_MODEL
    if request.param != "itself":
        config = AutoConfig.from_pretrained(TEST_MODEL, local_files_only=not ALLOW_DOWNLOAD)
        if request.param == "first_layers":
            config.num_hidden_layers = 24
            if getattr(config, "layer_types", None):
                config.layer_types = config.layer_types[:24]
            drafter = AutoModelForCausalLM.from_pretrained(
                TEST_MODEL, config=config, dtype=torch.float32, local_files_only=not ALLOW_DOWNLOAD)
        else:
            config.num_hidden_layers, config.hidden_size, config.intermediate_size = 1, 72, 96
            if getattr(config, "layer_types", None):
                config.layer_types = config.layer_types[:1]
            config.head_dim = 8
            torch.manual_seed(0)
            drafter = AutoModelForCausalLM.from_config(config)
        name = str(tmp_path_factory.mktemp("drafter"))
        # Not `drafter.save_pretrained`: it calls `Tensor.nelement`, which torchnative does not have.
        drafter.config.save_pretrained(name)
        weights = {key: value.float().contiguous().numpy() for key, value in drafter.state_dict().items()}
        save_file(weights, f"{name}/model.safetensors", metadata={"format": "pt"})
        AutoTokenizer.from_pretrained(TEST_MODEL, local_files_only=not ALLOW_DOWNLOAD).save_pretrained(name)
    before = engine._assistant_model
    engine._assistant_model = engine_module._load_assistant_model(
        name, 4, engine.model, engine.tokenizer, dict(local_files_only=not ALLOW_DOWNLOAD))
    engine.drafter_kind = request.param
    # `run` watches the model itself; what torchnative compiled in the background answers past it (test_compiled.py).
    compiled, engine._compiled = engine._compiled, None
    yield engine
    engine._compiled = compiled
    engine._assistant_model = before


def run(engine, prompt, monkeypatch, draft, **kwargs):
    """ `(text, prompt ids, generated ids, target passes)` of one request on the exclusive path. """
    sequences, passes = [], []
    generate = engine.model.generate

    def recording(**given):
        result = generate(**given)
        ids = getattr(result, "sequences", result)[0].tolist()
        sequences.append((ids[:given["input_ids"].shape[1]], ids[given["input_ids"].shape[1]:]))
        return result

    hook = engine.model.register_forward_hook(lambda *_: passes.append(1))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_batcher", None)
            patch.setattr(engine, "_compiled", None)  # else it answers from its graphs, once they are there
            patch.setattr(engine.model, "generate", recording)
            text = "".join(engine([{"role": "user", "content": prompt}], draft=draft,
                                  **{"max_new_tokens": 24, **kwargs}))
    finally:
        hook.remove()
    return text, *sequences[0], len(passes)


@pytest.fixture(scope="module")
def plain_replies():
    """ The replies without a drafter, which the three drafters are compared with: made once. """
    return {}


def near_tie(engine, ids, first, second, request):
    """ Whether the target, given `ids`, is within rounding of picking either token. """
    import torch

    with torch.no_grad():
        scores = engine.model(torch.tensor([ids["prompt"] + ids["common"]], device=engine.model.device)).logits[:, -1].float()
    if request.get("repeat_penalty", 1.0) != 1.0:
        from transformers import RepetitionPenaltyLogitsProcessor
        scores = RepetitionPenaltyLogitsProcessor(request["repeat_penalty"])(
            torch.tensor([ids["prompt"] + ids["common"]], device=scores.device), scores)
    if request["temperature"] == 0:
        return bool((scores[0, first] - scores[0, second]).abs() < NEAR_TIE)
    sampler = engine_module._ExclusiveSampler(
        request["temperature"], request.get("top_k", 40), request.get("top_p", 0.95), request.get("min_p", 0.05),
        request.get("typical_p", 1.0), request["seed"], len(ids["prompt"]))
    index = len(ids["common"])
    u, tokens = sampler.uniform(index), set()
    for moved in (u - NEAR_TIE, u, u + NEAR_TIE):
        sampler.draws[index] = min(max(moved, 0.0), 1.0)
        tokens.add(int(sampler(torch.tensor([ids["prompt"] + ids["common"]]), scores).argmax()))
    return {first, second} <= tokens


def assert_same_reply(engine, plain, drafted, request):
    _, prompt, expected, _ = plain
    _, _, got, _ = drafted
    if got == expected:
        assert drafted[0] == plain[0]
        return
    at = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), None)
    assert at is not None, f"one reply is a prefix of the other: {len(expected)} and {len(got)} tokens"
    assert not is_torchnative(), f"token {at} differs with a drafter: {expected[at]} and {got[at]}"
    assert near_tie(engine, dict(prompt=prompt, common=expected[:at]), expected[at], got[at], request), \
        f"token {at} differs with a drafter and is not a near tie: {expected[at]} and {got[at]}"


@pytest.mark.parametrize("kind", REQUESTS)
def test_a_drafter_does_not_change_the_reply(drafting_engine, plain_replies, monkeypatch, kind):
    request = REQUESTS[kind]
    for prompt in PROMPTS:
        if (kind, prompt) not in plain_replies:
            plain_replies[kind, prompt] = run(drafting_engine, prompt, monkeypatch, False, **request)
        plain = plain_replies[kind, prompt]
        drafted = run(drafting_engine, prompt, monkeypatch, True, **request)

        assert_same_reply(drafting_engine, plain, drafted, request)
        if drafting_engine.drafter_kind == "itself":
            # Always right, and drawing with the target's own numbers: five tokens a pass.
            assert drafted[3] <= -(-len(drafted[2]) // 5) + 1 < plain[3]


def test_a_session_cache_holds_exactly_the_accepted_tokens(drafting_engine, monkeypatch):
    request = REQUESTS["seeded"]
    kv = SessionKVCache()
    _, prompt, generated, _ = run(drafting_engine, PROMPTS[0], monkeypatch, True, session_kv=kv, **request)

    assert kv.seq_length() == len(prompt) + len(generated) - 1
    assert kv.token_ids == (prompt + generated)[:-1]

    # The next turn reuses it, with the reply a request without a cache or a drafter gets.
    again = PROMPTS[0] + " a city. Its river is"
    plain = run(drafting_engine, again, monkeypatch, False, **request)
    drafted = run(drafting_engine, again, monkeypatch, True, session_kv=kv, **request)
    assert_same_reply(drafting_engine, plain, drafted, request)
    # `generate` read the reused tokens a second time: the cache was longer than the conversation.
    assert kv.seq_length() == len(drafted[1]) + len(drafted[2]) - 1


def test_drafting_without_a_drafter_is_refused(engine, monkeypatch):
    # `drafting_engine` may still have one in the shared engine: it is module-scoped.
    monkeypatch.setattr(engine, "_assistant_model", None)
    with pytest.raises(ValueError, match="without a drafter"):
        list(engine([{"role": "user", "content": "Hi"}], draft=True))


def test_a_drafter_with_another_vocabulary_is_refused(engine, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL, local_files_only=not ALLOW_DOWNLOAD)
    tokenizer.add_tokens(["<another>"])
    tokenizer.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="vocabulary"):
        engine_module._load_assistant_model(str(tmp_path), 4, engine.model, engine.tokenizer, {})


def test_the_engine_loads_its_drafter_and_counts_its_memory(engine):
    import torch

    drafting = engine_module.Engine(
        TEST_MODEL, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE, batching=False,
        local_files_only=not ALLOW_DOWNLOAD, assistant_model=TEST_MODEL, num_assistant_tokens=3)

    assert drafting._assistant_model.generation_config.num_assistant_tokens == 3
    assert drafting.memory_bytes == 2 * engine_module.memory_bytes(drafting.model)
