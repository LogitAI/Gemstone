"""
The DFlash block-diffusion drafter (SPEC S1.18, #307): it may change how fast a reply comes, never the reply.

The target and the drafter are tiny Qwen3-shaped models with random weights, made on the spot and loaded from
disk the way real ones are, so nothing is downloaded. Random weights practically never draft the right
token; `oracle` replaces the drafter's answer with the target's own tokens, some of them spoiled, so that
blocks are accepted whole, in part and not at all.
"""
import json

import pytest

from api.src.main import engine as engine_module
from api.src.main.kv_cache import cache_argument
from api.src.main.settings import SessionKVCache
from api.tests.conftest import CHAT_TEMPLATE, TEST_DEVICE


VOCABULARY, MASK, TARGET_LAYERS, BLOCK = 96, 95, [0, 2], 6
SHAPE = dict(vocab_size=VOCABULARY, hidden_size=48, intermediate_size=64, num_attention_heads=4,
             num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
PROMPTS = ["w3 w14 w15 w9", "w2 w7 w18 w28 w18 w28", "w40"]
REQUESTS = {
    "greedy": dict(temperature=0),
    "seeded": dict(temperature=0.8, top_p=0.95, top_k=40, seed=7),
    "typical": dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, typical_p=0.9, seed=11),
    "penalty": dict(temperature=0.7, repeat_penalty=1.2, seed=3),
}


def save(weights, config, folder):
    from safetensors.numpy import save_file

    # Not `save_pretrained`: it calls `Tensor.nelement`, which torchnative does not have.
    weights = {key: (value.float() if value.is_floating_point() else value).contiguous().numpy() for key, value in weights.items()}
    save_file(weights, f"{folder}/model.safetensors", metadata={"format": "pt"})
    with open(f"{folder}/config.json", "w") as f:
        json.dump(config, f)


@pytest.fixture(scope="module")
def target_folder(tmp_path_factory):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    folder = tmp_path_factory.mktemp("target")
    words = {f"w{i}": i for i in range(VOCABULARY - 2)} | {"<unk>": VOCABULARY - 2, "<mask>": MASK}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<unk>").save_pretrained(folder)
    config = Qwen3Config(num_hidden_layers=4, tie_word_embeddings=False, bos_token_id=None, eos_token_id=None,
                         pad_token_id=None, initializer_range=0.5, **SHAPE)
    torch.manual_seed(1)
    save(Qwen3ForCausalLM(config).state_dict(), {**config.to_dict(), "architectures": ["Qwen3ForCausalLM"]}, folder)
    return str(folder)


@pytest.fixture(scope="module")
def drafter_folder(tmp_path_factory):
    return make_drafter(tmp_path_factory.mktemp("drafter"))


def make_drafter(folder, **changes):
    """ A checkpoint with the config layout and the tensor names of z-lab/Qwen3-4B-DFlash-b16. """
    import torch
    from api.src.main.models.qwen3_assistant import Qwen3AssistantConfig, Qwen3AssistantModel

    config = {
        **SHAPE, "architectures": ["DFlashDraftModel"], "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
        "model_type": "qwen3", "block_size": BLOCK, "num_hidden_layers": 2, "num_target_layers": 4,
        "layer_types": ["full_attention"] * 2, "rope_theta": 1000000, "tie_word_embeddings": True,
        "dflash_config": {"mask_token_id": MASK, "target_layer_ids": TARGET_LAYERS}, **changes}
    ours = Qwen3AssistantConfig.from_dflash("ours", {
        **config, "layer_types": None, "dflash_config": {"mask_token_id": MASK, "target_layer_ids": TARGET_LAYERS}})
    torch.manual_seed(2)
    model = Qwen3AssistantModel(ours)
    names = {"encoder.fc.weight": "fc.weight", "encoder.output_norm_enc.weight": "hidden_norm.weight"}
    save({names.get(key, key): value for key, value in model.state_dict().items()}, config, folder)
    # What a checkpoint ships as code must not run.
    (folder / "dflash.py").write_text("raise RuntimeError('code from the Hub was run')\n")
    return str(folder)


@pytest.fixture(scope="module")
def tiny(target_folder, drafter_folder):
    import torch

    return engine_module.Engine(
        target_folder, dtype=torch.float32, device=TEST_DEVICE, chat_template=CHAT_TEMPLATE, batching=False,
        local_files_only=True, assistant_model=drafter_folder)


def run(engine, prompt, monkeypatch, draft, **kwargs):
    """ `(text, prompt ids, generated ids, target passes)` of one request. """
    sequences, passes = [], []
    generate = engine.model.generate

    def recording(**given):
        result = generate(**given)
        ids = getattr(result, "sequences", result)[0].tolist()
        length = given["input_ids"].shape[1]
        sequences.append((ids[:length], ids[length:]))
        return result

    hook = engine.model.register_forward_hook(lambda *_: passes.append(1))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_compiled", None)  # else it answers from its graphs, once they are there
            patch.setattr(engine.model, "generate", recording)
            text = "".join(engine([{"role": "user", "content": prompt}], draft=draft, **{"max_new_tokens": 40, **kwargs}))
    finally:
        hook.remove()
    return text, *sequences[0], len(passes)


def oracle(engine, monkeypatch, prompt, reply, right):
    """
    Make the drafter propose the tokens of `reply`, all right (`right=None`) or wrong from the `right[i]`-th
    token on in its i-th block. The network itself still runs, so its cache takes part.
    """
    import torch

    drafter, forward, blocks = engine._assistant_model, engine._assistant_model.forward, []
    whole = prompt + reply

    def answering(noise_embeds, context_hidden_states, position_ids, **kwargs):
        out = forward(noise_embeds, context_hidden_states, position_ids=position_ids, **kwargs)
        assert torch.isfinite(out.last_hidden_state).all()
        # The block goes on where the accepted tokens end: the anchor has the next position, then the masks.
        first = int(position_ids[0, 0])
        assert position_ids[0].tolist() == list(range(first, first + position_ids.shape[1]))
        assert position_ids.shape[1] >= context_hidden_states.shape[1] + noise_embeds.shape[1]
        anchor = int(position_ids[0, -noise_embeds.shape[1]])
        assert noise_embeds.shape[1] == drafter.config.block_size
        limit = noise_embeds.shape[1] if right is None else right[len(blocks) % len(right)]
        tokens = [whole[at] if at < len(whole) else 0 for at in range(anchor + 1, anchor + noise_embeds.shape[1])]
        tokens = [token if i < limit else (token + 1) % VOCABULARY for i, token in enumerate(tokens)]
        blocks.append(tokens)
        # The head's own rows: their product with the head is largest at the token meant.
        head = engine.model.get_output_embeddings().weight
        rows = head / head.norm(dim=1, keepdim=True)
        out.last_hidden_state = torch.cat([rows[:1], rows[tokens]])[None] * 100
        return out

    monkeypatch.setattr(drafter, "forward", answering)
    return blocks


@pytest.mark.parametrize("kind", REQUESTS)
@pytest.mark.parametrize("right", ["random weights", "always", "partly"])
def test_a_dflash_drafter_does_not_change_the_reply(tiny, monkeypatch, kind, right):
    request = REQUESTS[kind]
    for prompt in PROMPTS:
        plain = run(tiny, prompt, monkeypatch, False, **request)
        assert len(plain[2]) == 40
        with monkeypatch.context() as patch:
            if right != "random weights":
                oracle(tiny, patch, plain[1], plain[2], None if right == "always" else [2, 0, 5, 1, 3])
            drafted = run(tiny, prompt, monkeypatch, True, **request)

        assert drafted[:3] == plain[:3]
        if right == "always" and kind == "greedy":
            # The prompt's pass gives one token, every later one the five drafted ones and its own.
            assert drafted[3] == 1 + -(-39 // BLOCK)
        elif right == "partly" and kind == "greedy":
            assert 1 + -(-39 // BLOCK) < drafted[3] < plain[3]


def test_the_reply_ends_inside_a_block(tiny, monkeypatch):
    plain = run(tiny, PROMPTS[0], monkeypatch, False, **REQUESTS["seeded"])
    end = next(token for i, token in enumerate(plain[2]) if i > 8 and token not in plain[2][:i])
    short = run(tiny, PROMPTS[0], monkeypatch, False, eos_token_id=end, **REQUESTS["seeded"])
    with monkeypatch.context() as patch:
        oracle(tiny, patch, plain[1], plain[2], None)
        drafted = run(tiny, PROMPTS[0], monkeypatch, True, eos_token_id=end, **REQUESTS["seeded"])

    assert short[2][-1] == end and len(short[2]) < 40
    assert drafted[:3] == short[:3]


@pytest.mark.parametrize("oracled", [False, True])
def test_a_session_cache_holds_exactly_the_accepted_tokens(tiny, monkeypatch, oracled):
    request, kv = REQUESTS["seeded"], SessionKVCache()
    for prompt in (PROMPTS[1], PROMPTS[1] + " w5 w6 w7"):
        plain = run(tiny, prompt, monkeypatch, False, **request)
        with monkeypatch.context() as patch:
            if oracled:
                oracle(tiny, patch, plain[1], plain[2], [3, 5, 0])
            drafted = run(tiny, prompt, monkeypatch, True, session_kv=kv, **request)

        assert drafted[:3] == plain[:3]
        assert kv.token_ids == (drafted[1] + drafted[2])[:-1]
        assert kv.seq_length() == len(kv.token_ids)


def test_the_context_cache_gives_what_one_pass_over_the_whole_context_gives(tiny):
    """ Blocks accepted in part: each call adds only the accepted tokens' hidden states to the cache. """
    import torch
    from transformers.cache_utils import DFlashCache

    drafter = tiny._assistant_model
    torch.manual_seed(3)
    width = SHAPE["hidden_size"]
    context, cache = torch.randn(1, 23, width * len(TARGET_LAYERS), device=drafter.device), DFlashCache(config=drafter.config)
    cache.activate_past_recording()
    at = 0
    with torch.no_grad():
        for accepted in (9, 1, 6, 2, 5):
            block = torch.randn(1, BLOCK, width, device=drafter.device)
            if at:
                cache.crop(-BLOCK)
            positions = torch.arange(at + accepted + BLOCK, device=drafter.device)[None]
            step = drafter(block, context[:, at:at + accepted], position_ids=positions, **{cache_argument(): cache}).last_hidden_state
            at += accepted
            whole = drafter(block, context[:, :at], position_ids=positions).last_hidden_state
            assert torch.allclose(step, whole, atol=1e-4, rtol=1e-4)
    assert at == 23


def test_a_block_sees_itself_both_ways_and_the_context_in_order(tiny):
    import torch

    drafter, width = tiny._assistant_model, SHAPE["hidden_size"]
    torch.manual_seed(4)
    block = torch.randn(1, BLOCK, width, device=drafter.device)
    context = torch.randn(1, 7, width * len(TARGET_LAYERS), device=drafter.device)
    positions = torch.arange(7 + BLOCK, device=drafter.device)[None]
    with torch.no_grad():
        out = drafter(block, context, position_ids=positions).last_hidden_state
        later = block.clone()
        later[:, -1] += 1
        assert not torch.allclose(out[:, 0], drafter(later, context, position_ids=positions).last_hidden_state[:, 0], atol=1e-4)
        assert not torch.allclose(out, drafter(block, context.flip(1), position_ids=positions).last_hidden_state, atol=1e-4)
        # The projected context is normalised (RMSNorm), so its scale does not matter.
        assert torch.allclose(out, drafter(block, context * 8, position_ids=positions).last_hidden_state, atol=1e-4)
        # Only the distances between positions matter (rotary).
        assert torch.allclose(out, drafter(block, context, position_ids=positions + 50).last_hidden_state, atol=1e-3)


def test_the_eager_attention_and_the_default_positions_give_the_same(tiny):
    import torch

    drafter, width = tiny._assistant_model, SHAPE["hidden_size"]
    torch.manual_seed(5)
    block = torch.randn(1, BLOCK, width, device=drafter.device)
    context = torch.randn(1, 7, width * len(TARGET_LAYERS), device=drafter.device)
    seen = []
    hook = drafter.layers[0].self_attn.register_forward_hook(lambda _, args, output: seen.append(output))
    implementation = drafter.config._attn_implementation
    try:
        with torch.no_grad():
            out = drafter(block, context, position_ids=torch.arange(7 + BLOCK, device=drafter.device)[None])
            drafter.config._attn_implementation = "eager"
            eager = drafter(block, context)
    finally:
        drafter.config._attn_implementation = implementation
        hook.remove()
    assert torch.allclose(out.last_hidden_state, eager.last_hidden_state, atol=1e-4)
    # (attn_output, attn_weights): every token of the block sees the whole context and the whole block.
    assert seen[1][1].shape == (1, SHAPE["num_attention_heads"], BLOCK, 7 + BLOCK) and (seen[1][1] > 0).all()


def test_a_shorter_block_and_the_memory(tiny, drafter_folder):
    whole = engine_module._load_assistant_model(drafter_folder, None, tiny.model, tiny.tokenizer, {})
    short = engine_module._load_assistant_model(drafter_folder, 2, tiny.model, tiny.tokenizer, {})
    assert (whole.config.block_size, short.config.block_size) == (BLOCK, 3)
    assert tiny.memory_bytes == engine_module.memory_bytes(tiny.model) + engine_module.memory_bytes(whole)
    for wrong in (0, BLOCK):
        with pytest.raises(ValueError, match="num_assistant_tokens"):
            engine_module._load_assistant_model(drafter_folder, wrong, tiny.model, tiny.tokenizer, {})


@pytest.mark.parametrize("changes, message", [
    (dict(hidden_size=32), "hidden size"),
    (dict(vocab_size=VOCABULARY + 1), "vocabulary size"),
    (dict(num_target_layers=5), "number of target layers"),
    (dict(dflash_config={"target_layer_ids": TARGET_LAYERS}), "mask_token_id"),
    (dict(layer_types=["full_attention", "sliding_attention"]), "full attention"),
    (dict(num_hidden_layers=3, layer_types=["full_attention"] * 3), "tensors"),
])
def test_a_drafter_for_another_target_is_refused(tiny, tmp_path, changes, message):
    folder = make_drafter(tmp_path, **changes)
    if message == "tensors":  # A config that promises a layer more than the file has.
        make_drafter(tmp_path)
        config = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps({**config, **changes}))
    with pytest.raises(ValueError, match=message):
        engine_module._load_assistant_model(folder, None, tiny.model, tiny.tokenizer, {})


def test_no_kernels_are_taken_from_the_hub(tiny):
    """ From 5.25 on transformers would look for replacement layers on the Hub, and run them, on every load. """
    assert not tiny.model.use_kernels and not tiny._assistant_model.use_kernels
