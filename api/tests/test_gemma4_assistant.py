"""
Gemma 4's own drafter (SPEC S1.18, #307): it may change how fast a reply comes, never the reply.

The target and the drafter are tiny Gemma 4 models with random weights, made on the spot and loaded from disk
the way real ones are, so nothing is downloaded. The sliding window is shorter than the replies. Random weights
practically never draft the right token; `oracle` replaces the drafter's answer with the target's own tokens,
some of them spoiled, so that blocks are accepted whole, in part and not at all.
"""
import json
import threading

import pytest

from api.src.main import engine as engine_module
from api.src.main.settings import SessionKVCache
from api.tests.conftest import CHAT_TEMPLATE, TEST_DEVICE, capability_skip_reason
from api.tests.test_dflash import PROMPTS, REQUESTS, run, save


VOCABULARY, WINDOW, BLOCK = 96, 8, 5
SHAPE = dict(vocab_size=VOCABULARY, head_dim=16, global_head_dim=16, num_attention_heads=4, num_key_value_heads=2,
             sliding_window=WINDOW, max_position_embeddings=512, bos_token_id=None, eos_token_id=None, pad_token_id=0)
LAYERS = ["sliding_attention", "full_attention"]


def save_model(model, folder):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = {f"w{i}": i for i in range(VOCABULARY - 1)} | {"<unk>": VOCABULARY - 1}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<unk>").save_pretrained(folder)
    tied = {key for key in model.state_dict() if key == "lm_head.weight" and model.config.tie_word_embeddings}
    save({key: value for key, value in model.state_dict().items() if key not in tied},
         {**model.config.to_dict(), "architectures": [type(model).__name__]}, folder)
    return str(folder)


def make_target(folder, multimodal=False, shared=2):
    import torch
    from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig

    engine_module.repair_kv_sharing()
    config = Gemma4TextConfig(
        hidden_size=48, intermediate_size=64, num_hidden_layers=6, num_kv_shared_layers=shared, layer_types=LAYERS * 3,
        hidden_size_per_layer_input=8, vocab_size_per_layer_input=VOCABULARY, initializer_range=0.5,
        tie_word_embeddings=False, **SHAPE)
    torch.manual_seed(1)
    if multimodal:
        config = Gemma4Config(
            text_config=config, tie_word_embeddings=False,
            vision_config=dict(hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                               num_key_value_heads=2, head_dim=16, position_embedding_size=64),
            audio_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=32,
                              subsampling_conv_channels=(8, 8)))
        return save_model(Gemma4ForConditionalGeneration(config), folder)
    return save_model(Gemma4ForCausalLM(config), folder)


def make_drafter(folder, backbone=48, ordered=False):
    import torch
    from transformers import Gemma4AssistantConfig, Gemma4AssistantForCausalLM, Gemma4TextConfig

    engine_module.repair_kv_sharing()
    text = Gemma4TextConfig(
        hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_kv_shared_layers=2, layer_types=LAYERS,
        hidden_size_per_layer_input=0, vocab_size_per_layer_input=0, initializer_range=0.5, **SHAPE)
    torch.manual_seed(2)
    model = Gemma4AssistantForCausalLM(Gemma4AssistantConfig(
        text_config=text, backbone_hidden_size=backbone, use_ordered_embeddings=ordered, num_centroids=8,
        centroid_intermediate_top_k=2))
    if ordered:
        model.masked_embedding.token_ordering.copy_(torch.randperm(VOCABULARY))
    save_model(model, folder)
    (folder / "generation_config.json").write_text(json.dumps(
        {"num_assistant_tokens": BLOCK, "num_assistant_tokens_schedule": "constant", "is_assistant": True}))
    return str(folder)


def load(target, drafter, **kwargs):
    import torch

    return engine_module.Engine(target, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE,
                                local_files_only=True, assistant_model=drafter,
                                **{"batching": False, "num_assistant_tokens": BLOCK if drafter else None, **kwargs})


@pytest.fixture(scope="module")
def gemma4():
    """ Skips where torchnative cannot load Gemma 4 yet, by trying it; never on PyTorch. """
    reason = capability_skip_reason("gemma4")
    if reason:
        pytest.skip(reason)


@pytest.fixture(scope="module")
def drafter_folder(tmp_path_factory):
    return make_drafter(tmp_path_factory.mktemp("drafter"))


# The checkpoints on the Hub are the multimodal class; a target may also share no layers of its own.
@pytest.fixture(scope="module", params=["text", "multimodal", "no shared layers"])
def tiny(gemma4, request, drafter_folder, tmp_path_factory):
    folder = make_target(tmp_path_factory.mktemp("target"), request.param == "multimodal",
                         0 if request.param == "no shared layers" else 2)
    return load(folder, drafter_folder)


def oracle(engine, monkeypatch, whole, right):
    """
    Make the drafter propose the tokens of `whole`, all right (`right=None`) or wrong from the `right[i]`-th
    token on in its i-th block. The network itself still runs.
    """
    import torch

    forward, calls = engine._assistant_model.forward, []

    def answering(**given):
        out = forward(**given)
        assert torch.isfinite(out.last_hidden_state).all()
        at = int(given["position_ids"][0, 0])
        drafted = sum(position == at for position in calls)
        calls.append(at)
        token = whole[at + 1 + drafted] if at + 1 + drafted < len(whole) else 0
        if right is not None and drafted >= right[(len(set(calls)) - 1) % len(right)]:
            token = (token + 1) % VOCABULARY
        out.logits = torch.nn.functional.one_hot(torch.tensor([[token]]), VOCABULARY).float()
        return out

    monkeypatch.setattr(engine._assistant_model, "forward", answering)


@pytest.mark.parametrize("kind", REQUESTS)
@pytest.mark.parametrize("right", ["random weights", "always", "partly"])
def test_gemma4s_drafter_does_not_change_the_reply(tiny, monkeypatch, kind, right):
    request = REQUESTS[kind]
    for prompt in PROMPTS:
        plain = run(tiny, prompt, monkeypatch, False, **request)
        assert len(plain[2]) == 40 and len(set(plain[2])) > 5
        with monkeypatch.context() as patch:
            if right != "random weights":
                oracle(tiny, patch, plain[1] + plain[2], None if right == "always" else [2, 0, 5, 1, 3])
            drafted = run(tiny, prompt, monkeypatch, True, **request)

        assert drafted[:3] == plain[:3]
        if right == "always":
            # The prompt's pass gives one token, every later one the five drafted ones and its own.
            assert drafted[3] == 1 + -(-39 // (BLOCK + 1))
        elif right == "partly":
            assert 1 + -(-39 // (BLOCK + 1)) < drafted[3] < plain[3]


def test_the_drafter_reads_the_accepted_tokens_only(tiny, monkeypatch):
    import torch

    plain = run(tiny, PROMPTS[0], monkeypatch, False, temperature=0)
    whole, read = plain[1] + plain[2], {}
    oracle(tiny, monkeypatch, whole, [2, 0, 5, 1, 3])
    answering = tiny._assistant_model.forward
    monkeypatch.setattr(tiny._assistant_model, "forward", lambda **given: (
        read.setdefault(int(given["position_ids"][0, 0]), given["shared_kv_states"]), answering(**given))[1])
    run(tiny, PROMPTS[0], monkeypatch, True, temperature=0)

    assert max(read) > len(plain[1]) + 3 * WINDOW
    for position, states in read.items():
        with torch.no_grad():
            right = tiny.model(torch.tensor([whole[:position]]), use_cache=True, return_shared_kv_states=True).shared_kv_states
        assert states["full_attention"][0].shape[2] == position
        assert states["sliding_attention"][0].shape[2] >= min(position, WINDOW)
        for kind in LAYERS:
            for got, expected in zip(states[kind], right[kind]):
                assert torch.allclose(got, expected[:, :, -got.shape[2]:], atol=1e-4), (position, kind)


def test_another_thread_drafts_undisturbed_meanwhile():
    """ The compile in the background drafts with the same assistant while a request is answered. """
    import torch
    from api.src.main.models.gemma4_assistant import only_accepted_kv

    class Given(torch.nn.Module):
        def forward(self, shared_kv_states=None, position_ids=None):
            return shared_kv_states

    assistant, given = Given(), dict(full_attention=(torch.ones(1, 1, 5, 2),) * 2)
    ask = lambda: assistant(shared_kv_states=given, position_ids=torch.tensor([[2]]))  # noqa: E731
    seen, errors = [], []

    def compile_thread():
        try:
            seen.append(ask())
        except BaseException as error:
            errors.append(repr(error))

    with only_accepted_kv(torch.nn.Identity(), assistant):
        thread = threading.Thread(target=compile_thread)
        thread.start()
        thread.join(20)
    assert not errors and seen[0] is given


@pytest.mark.parametrize("draft", [False, True])
def test_a_session_of_three_turns(tiny, monkeypatch, draft):
    request, kv, prompt = REQUESTS["seeded"], SessionKVCache(), PROMPTS[0]
    for turn in ("w5 w6", "w7", ""):
        plain = run(tiny, prompt, monkeypatch, False, **request)
        got = run(tiny, prompt, monkeypatch, draft, session_kv=kv, **request)
        assert got[:3] == plain[:3]
        assert kv.seq_length() == len(got[1]) + len(got[2]) - 1
        prompt += f" {got[0]} {turn}"


def test_a_session_reads_only_new_tokens_when_it_can(tiny, monkeypatch):
    from api.src.main.kv_cache import can_rewind

    kv, request = SessionKVCache(), REQUESTS["greedy"]
    first = run(tiny, PROMPTS[0], monkeypatch, True, session_kv=kv, **request)
    held = first[1] + first[2]
    assert kv.prepare(tiny.model_id, held) is kv.past_key_values is not None  # nothing to take back
    assert not can_rewind(kv.past_key_values, kv.seq_length() - 1)  # the window is full
    assert kv.prepare(tiny.model_id, held[:-3]) is None and kv.seq_length() == 0


def test_cancel_in_the_middle_of_a_reply(tiny, monkeypatch):
    kv, cancel = SessionKVCache(), threading.Event()
    ask = lambda **kwargs: tiny([{"role": "user", "content": PROMPTS[0]}], max_new_tokens=300, temperature=0, **kwargs)
    whole = "".join(ask(draft=False))
    pieces = []
    for text in ask(draft=True, session_kv=kv, cancel=cancel):
        pieces.append(text)
        cancel.set()
    part = "".join(pieces)
    assert part and part != whole and whole.startswith(part)
    # The model is free, the engine's hooks are gone, and the session goes on. The compile in the background
    # drafts with the same assistant and may have a hook of its own there at any time.
    hooks = [*tiny.model._forward_hooks.values(), *tiny._assistant_model._forward_pre_hooks.values()]
    assert not [hook for hook in hooks if hook.__module__.startswith("api.")]
    assert "".join(ask(draft=True, session_kv=kv)) == whole


def test_the_block_length_and_the_limits_come_from_the_checkpoints(tiny, drafter_folder):
    assert tiny.context_length == 512
    for asked, expected in ((None, 2 if TEST_DEVICE == "cpu" else BLOCK), (3, 3)):
        chosen = engine_module._load_assistant_model(drafter_folder, asked, tiny.model, tiny.tokenizer, dict(local_files_only=True))
        assert chosen.generation_config.num_assistant_tokens == expected


def test_a_phone_drafts_one_token(tiny, drafter_folder, monkeypatch):
    if TEST_DEVICE != "cpu":
        pytest.skip("a phone runs the model on its CPU")
    from api.src.main import registry
    monkeypatch.setattr(registry, "on_phone", lambda: True)
    load = lambda asked: engine_module._load_assistant_model(drafter_folder, asked, tiny.model, tiny.tokenizer, dict(local_files_only=True))
    assert load(None).generation_config.num_assistant_tokens == 1
    assert load(3).generation_config.num_assistant_tokens == 3


def test_a_drafter_that_cannot_be_used_leaves_the_model_without_one(tiny, tmp_path, caplog):
    ask = [{"role": "user", "content": PROMPTS[0]}]
    load = lambda speculation: engine_module.Engine(tiny.model_id, assistant_model=str(tmp_path / "gone"), speculation=speculation,
                                      dtype=tiny.model.dtype, device=TEST_DEVICE, chat_template=tiny.chat_template, local_files_only=True, batching=False, compiled=False)
    plain = load("auto")
    assert plain.speculation == "off" and "answers without its drafter" in caplog.text
    assert "".join(plain(ask, max_new_tokens=20, temperature=0)) == "".join(tiny(ask, draft=False, max_new_tokens=20, temperature=0))
    with pytest.raises(Exception):  # named by the caller itself, for `draft=True`
        load("off")


def test_the_drafters_table_stays_in_its_file_where_the_torch_can_do_that(tiny, tmp_path, monkeypatch):
    """ 268 of the E4B drafter's 314 MB in float32 are its table, which its file has in bfloat16. """
    import torch
    from safetensors.torch import load_file, save_file

    if TEST_DEVICE != "cpu":
        pytest.skip("the table is left in its file on the CPU only")
    folder = make_drafter(tmp_path, ordered=True)
    weights = load_file(tmp_path / "model.safetensors")
    save_file({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in weights.items()},
              tmp_path / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((tmp_path / "config.json").read_text())
    config["dtype"] = config["text_config"]["dtype"] = "bfloat16"
    (tmp_path / "config.json").write_text(json.dumps(config))

    load = lambda: engine_module._load_assistant_model(folder, None, tiny.model, tiny.tokenizer, dict(local_files_only=True))
    real, seen = engine_module._table_in_file(), []
    monkeypatch.setattr(engine_module, "_table_in_file", lambda: None)
    whole = load()
    assert whole.lm_head.weight.dtype == torch.float32
    monkeypatch.setattr(engine_module, "_table_in_file", lambda: lambda model, dtype: seen.append((model.lm_head.weight.dtype, dtype)))
    load()
    assert seen == [(torch.bfloat16, torch.float32)]
    if real is None:
        return
    monkeypatch.setattr(engine_module, "_table_in_file", lambda: real)
    lean = load()
    table = whole.lm_head.weight
    assert not [p for p in lean.parameters() if p.shape == table.shape] and {p.dtype for p in lean.parameters()} == {torch.float32}
    ids = torch.arange(VOCABULARY)
    assert torch.equal(lean.lm_head.weight[ids], table[ids])


@pytest.mark.parametrize("kind", REQUESTS)
@pytest.mark.parametrize("session", [False, True])
def test_a_reply_that_drafting_slows_down_goes_on_without_it(tiny, monkeypatch, kind, session):
    request, ask = REQUESTS[kind], [{"role": "user", "content": PROMPTS[0]}]
    kvs = [SessionKVCache() if session else None for _ in range(2)]
    if tiny._compiled is not None:  # its compile runs the drafter as well, and its graphs answer past the hook
        background = getattr(tiny._compiled, "torchnative_compile", {}).get("background")
        if background is not None:
            background.wait(120)
        monkeypatch.setattr(tiny, "_compiled", None)
    drafts = []
    hook = tiny._assistant_model.register_forward_hook(lambda *_: drafts.append(1))
    monkeypatch.setattr(tiny, "speculation", "auto")
    counts, replies = [], []
    try:
        for plain_speed, kv in ((1e-9, kvs[0]), (1e9, kvs[1])):
            speeds = engine_module._DraftSpeeds()
            speeds._plain = plain_speed
            monkeypatch.setattr(tiny, "_speeds", speeds)
            drafts.clear()
            replies.append("".join(tiny(ask, max_new_tokens=60, session_kv=kv, **request)))
            counts.append(len(drafts))
            if session:  # the next turn finds a cache it can use
                replies[-1] += "|" + "".join(tiny(ask, draft=False, max_new_tokens=20, session_kv=kv, **request))
    finally:
        hook.remove()
    assert replies[0] == replies[1] and replies[0]
    assert 0 < counts[1] < counts[0] / 2
    # A request that asks for the drafter keeps it.
    drafts.clear()
    hook = tiny._assistant_model.register_forward_hook(lambda *_: drafts.append(1))
    try:
        "".join(tiny(ask, draft=True, max_new_tokens=60, **request))
    finally:
        hook.remove()
    assert len(drafts) == counts[0]
    if session:
        assert kvs[0].seq_length() == kvs[1].seq_length()


def test_what_the_compile_hooks_is_not_the_drafter_of_the_requests(tiny):
    """ torchnative hooks the drafter while it compiles. A request that met such a hook half registered failed. """
    if tiny._compiled is None:
        pytest.skip("only torchnative compiles in the background")
    own, theirs = tiny._assistant_model, tiny._compiled_assistant
    assert [a is b for a, b in zip(own.parameters(), theirs.parameters(), strict=True)].count(False) == 0
    hook = theirs.register_forward_pre_hook(lambda _, args, kwargs: None, with_kwargs=True)
    try:
        assert hook.id in theirs._forward_pre_hooks and hook.id not in own._forward_pre_hooks
        assert hook.id not in own._forward_pre_hooks_with_kwargs
    finally:
        hook.remove()


@pytest.mark.parametrize("session", [False, True])
def test_a_drafting_request_runs_on_the_compiled_model(tiny, monkeypatch, session):
    if tiny._compiled is None or not tiny._compiled_drafts:
        pytest.skip("this torch does not compile the check of drafted tokens (torchnative#623)")
    background = tiny._compiled.torchnative_compile["background"]
    assert background.wait(120), background.error
    fast, calls = tiny._compiled, []
    hook = fast.register_forward_hook(lambda *_: calls.append(1))
    kv = SessionKVCache() if session else None
    prompt = PROMPTS[0]
    try:
        for turn in ("w5 w6", "w7", ""):
            for request in REQUESTS.values():
                ask = lambda **how: "".join(tiny([{"role": "user", "content": prompt}], max_new_tokens=40, **request, **how))  # noqa: E731
                held, tiny._compiled = tiny._compiled, None
                try:
                    plain = ask(draft=False)
                finally:
                    tiny._compiled = held
                calls.clear()
                assert ask(draft=True, session_kv=kv) == plain
                assert calls, "the request ran on the uncompiled model"
            prompt += f" {plain} {turn}"
    finally:
        hook.remove()


def test_a_drafter_with_ordered_embeddings(gemma4, tmp_path_factory, monkeypatch):
    """ The drafters of E2B and E4B compute the logits of a few groups of tokens only. """
    engine = load(make_target(tmp_path_factory.mktemp("target")), make_drafter(tmp_path_factory.mktemp("drafter"), ordered=True))
    plain = run(engine, PROMPTS[0], monkeypatch, False, **REQUESTS["seeded"])
    assert run(engine, PROMPTS[0], monkeypatch, True, **REQUESTS["seeded"])[:3] == plain[:3]


def test_a_drafter_for_another_target_is_refused(tiny, drafter_folder, tmp_path):
    from types import SimpleNamespace
    from transformers import Qwen3Config

    with pytest.raises(ValueError, match="hidden size 64, not 48"):
        engine_module._load_assistant_model(make_drafter(tmp_path, backbone=64), None, tiny.model, tiny.tokenizer, {})
    with pytest.raises(ValueError, match="made for a Gemma 4 model, not for qwen3"):
        engine_module._load_assistant_model(drafter_folder, None, SimpleNamespace(config=Qwen3Config()), tiny.tokenizer, {})


def test_the_vision_and_audio_towers_are_not_loaded(gemma4, tmp_path):
    import torch
    from safetensors.torch import load_file
    from api.src.main.registry import safetensors_stats
    from api.src.main.models.gemma4_assistant import TOWER_PREFIXES

    folder = make_target(tmp_path, multimodal=True)
    tensors = load_file(f"{folder}/model.safetensors")
    towers = {key: value for key, value in tensors.items() if key.startswith(TOWER_PREFIXES)}
    assert {key.split(".")[1] for key in towers} == {"vision_tower", "audio_tower", "embed_vision", "embed_audio"}

    engine = load(folder, None)
    loaded = engine.model.state_dict()
    assert {key.replace("model.language_model.", "model.") for key in tensors.keys() - towers.keys()} == set(loaded)
    for key, value in tensors.items():
        if key not in towers:
            assert torch.equal(loaded[key.replace("model.language_model.", "model.")], value), key
    # The estimate made before loading counts the same tensors.
    assert safetensors_stats(folder, TOWER_PREFIXES)[0] == sum(value.numel() for value in loaded.values())
    assert safetensors_stats(folder)[0] > safetensors_stats(folder, TOWER_PREFIXES)[0]


def make_quantised_target(folder):
    """ A target stored as `google/gemma-4-*-qat-mobile-transformers` are: packed integers and their scales. """
    import torch
    from transformers import AutoConfig, Gemma4ForConditionalGeneration
    from transformers.integrations.gemma_quant import replace_with_quant_layers
    from transformers.utils.quantization_config import GemmaQuantizationConfig

    settings = dict(
        num_bits=4, quantize_embeddings=True,
        module_quant_configs={r"^lm_head$": {"num_bits": 8}, r"language_model\.embed_tokens$": {"num_bits": 8},
                              r"language_model\.embed_tokens_per_layer$": {"num_bits": 2}},
        modules_to_not_convert=["model.vision_tower", "model.audio_tower", "model.embed_audio", "model.embed_vision",
                                "per_layer_model_projection"])
    model = Gemma4ForConditionalGeneration(AutoConfig.from_pretrained(make_target(folder, multimodal=True)))
    replace_with_quant_layers(model, GemmaQuantizationConfig(**settings), settings["modules_to_not_convert"])
    torch.manual_seed(3)
    for name, value in model.named_parameters():
        if not value.is_floating_point():
            kind = torch.iinfo(value.dtype)
            value.data = torch.randint(kind.min, kind.max + 1, value.shape, dtype=value.dtype)
        elif name.endswith(("weight_scale", "embedding_scale")):
            value.data.fill_(0.05)
    save(dict(model.state_dict()), {**model.config.to_dict(), "architectures": [type(model).__name__],
                                    "quantization_config": dict(quant_method="gemma", **settings)}, folder)
    return str(folder)


def test_a_quantised_target_drafts_and_replies_the_same(gemma4, tmp_path, drafter_folder):
    reason = capability_skip_reason("gemma_quantizer")
    if reason:
        pytest.skip(reason)
    engine = load(make_quantised_target(tmp_path), drafter_folder)
    from transformers.integrations.gemma_quant import QuantizedEmbedding
    assert isinstance(engine.model.get_input_embeddings(), QuantizedEmbedding)
    drafted = []
    engine._assistant_model.register_forward_hook(lambda *_: drafted.append(1))
    replies = []
    for draft in (False, True):
        assert not drafted
        replies.append("".join(engine([{"role": "user", "content": "w3 w14 w15"}], draft=draft, temperature=0, max_new_tokens=24)))
    assert drafted and replies[0] and replies[0] == replies[1]


def test_a_quantised_target_loads_without_its_towers_and_answers_the_same(gemma4, tmp_path):
    import torch
    from transformers import Gemma4ForConditionalGeneration

    reason = capability_skip_reason("gemma_quantizer")
    if reason:
        pytest.skip(reason)
    folder = make_quantised_target(tmp_path)
    model = engine_module.Engine(folder, batching=False).model
    names = [name for name, _ in model.named_modules()]
    assert not [name for name in names if "tower" in name or "embed_vision" in name or "embed_audio" in name]
    whole = Gemma4ForConditionalGeneration.from_pretrained(folder).eval()
    ids = torch.tensor([[3, 14, 15, 9, 26]])
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, whole(input_ids=ids).logits)
    bits = lambda m, part: {n.split(part)[-1]: (type(x).__name__, x.num_bits) for n, x in m.named_modules() if hasattr(x, "num_bits")}
    assert bits(model, "model.") == bits(whole, "language_model.")


def test_torchnative_computes_a_quantised_target_in_float32(gemma4, tmp_path, monkeypatch):
    """ Its compile refuses the bfloat16 these checkpoints name (0.1.0b12), and every token was twice as slow. """
    import torch

    reason = capability_skip_reason("gemma_quantizer")
    if reason:
        pytest.skip(reason)
    folder = make_quantised_target(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    config["dtype"] = config["text_config"]["dtype"] = "bfloat16"
    path.write_text(json.dumps(config))

    for torchnative, dtype, expected in (
            (True, None, torch.float32), (True, torch.bfloat16, torch.bfloat16), (False, None, torch.bfloat16)):
        monkeypatch.setattr(engine_module, "_use_torchnative_quantizers", lambda: torchnative)
        assert engine_module.Engine(folder, batching=False, compiled=False, dtype=dtype).model.model.norm.weight.dtype == expected


def test_the_settings_of_a_quantised_checkpoint_go_by_the_names_of_the_language_model():
    settings = {"quant_method": "gemma", "num_bits": 4, "modules_to_not_convert": ["model.vision_tower", "model.language_model.norm"],
                "module_quant_configs": {r"language_model\.embed_tokens$": {"num_bits": 2},
                                         r"^model\.language_model\.layers\.\d+\.mlp\.": {"num_bits": 8}, "^lm_head$": {"num_bits": 2}}}
    whole = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}
    config = engine_module.text_only({**whole, "quantization_config": settings})["config"]
    assert config.quantization_config == {
        **settings, "modules_to_not_convert": ["model.vision_tower", "model.norm"],
        "module_quant_configs": {r"model\.embed_tokens$": {"num_bits": 2}, r"^model\.layers\.\d+\.mlp\.": {"num_bits": 8},
                                 "^lm_head$": {"num_bits": 2}}}


def test_a_checkpoint_quantised_another_way_and_another_model_load_whole():
    whole = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}
    assert set(engine_module.text_only(whole)) == {"config", "key_mapping"}
    assert engine_module.text_only({**whole, "quantization_config": {"quant_method": "awq"}}) == {}
    assert engine_module.text_only({"model_type": "gemma4_text"}) == engine_module.text_only({"model_type": "qwen3"}) == {}


def test_a_quantised_target_runs_from_its_integers_on_torchnative(gemma4, tmp_path):
    hf = pytest.importorskip("torchnative.quant.hf")
    if not hasattr(hf, "GemmaQuantizedLinear") or capability_skip_reason("gemma_quantizer"):
        pytest.skip("this torchnative does not read Gemma's packed weights (torchnative#596)")
    model = engine_module.Engine(make_quantised_target(tmp_path), batching=False).model
    # the layers whose width is a whole number of blocks
    assert "GemmaQuantizedLinear" in {type(module).__name__ for module in model.modules()}


def test_the_registry_serves_gemma4_and_not_its_drafter():
    from api.src.main.registry import is_causal_lm

    assert is_causal_lm({"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4"})
    assert not is_causal_lm({"architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant"})
    assert not is_causal_lm({"architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl"})
