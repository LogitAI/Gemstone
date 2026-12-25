"""
The block-diffusion drafter of DFlash (arXiv 2602.06036) for a Qwen3 target (SPEC S1.18, #307).

Written from the paper, the checkpoint's config and its tensor names. A checkpoint's own Python files are
never downloaded or run. transformers' `generate(speculation_type="dflash")` owns the loop: it embeds the
block with the target's embedding, passes the target's hidden states, applies the target's output head and
verifies the block. This module is the network in between.

A block is the last accepted token followed by mask tokens. One forward pass predicts all of the masked ones:
they attend to each other in both directions and to every accepted token before the block. Those accepted
tokens are not read as tokens: the hidden states the target had for them, joined and projected once, are
extra keys and values in every layer, and stay in the drafter's KV cache.
"""
import torch
from torch import nn
from transformers import PreTrainedModel, Qwen3Config
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half,
)


ARCHITECTURE = "DFlashDraftModel"


class _Attention(nn.Module):
    """ The block's queries over the context's and the block's own keys and values. """

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx, self.head_dim = layer_idx, config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        width, bias = config.hidden_size, config.attention_bias
        self.q_proj = nn.Linear(width, config.num_attention_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(width, config.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(width, config.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, width, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def heads(self, states):
        return states.view(1, states.shape[1], -1, self.head_dim)

    def forward(self, block, context, rotary, cache):
        cos, sin = (table.unsqueeze(1) for table in rotary)
        length = block.shape[1]
        both = torch.cat([context, block], dim=1)
        query = self.q_norm(self.heads(self.q_proj(block))).transpose(1, 2)
        key = self.k_norm(self.heads(self.k_proj(both))).transpose(1, 2)
        value = self.heads(self.v_proj(both)).transpose(1, 2)
        query = query * cos[:, :, -length:] + rotate_half(query) * sin[:, :, -length:]
        key = key * cos + rotate_half(key) * sin
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        if self.groups > 1:
            key, value = (states.repeat_interleave(self.groups, dim=1) for states in (key, value))
        # No mask: everything in the cache comes before the block, and the block sees itself both ways.
        mixed = nn.functional.scaled_dot_product_attention(query, key, value)
        return self.o_proj(mixed.transpose(1, 2).reshape(1, length, -1))


class _Layer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = _Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, block, context, rotary, cache):
        block = block + self.self_attn(self.input_layernorm(block), context, rotary, cache)
        return block + self.mlp(self.post_attention_layernorm(block))


class DFlashDrafter(PreTrainedModel):
    config_class = Qwen3Config
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(_Layer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.Linear(len(config.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.post_init()

    def forward(self, noise_embeds, context_hidden_states, position_ids, attention_mask=None, past_key_values=None):
        """
        `noise_embeds` are the block's embeddings, `context_hidden_states` the target's hidden states of the
        tokens accepted since the last call, joined along the last dimension. `position_ids` end with the block.
        With a reused session cache the target reads only the new tokens, so there are more positions than hidden
        states: the last ones belong to them. `attention_mask` is not needed: one sequence, without padding.
        """
        context = self.hidden_norm(self.fc(context_hidden_states.to(noise_embeds.dtype)))
        length = context.shape[1] + noise_embeds.shape[1]
        rotary = self.rotary_emb(noise_embeds, position_ids[:, -length:])
        block = noise_embeds
        for layer in self.layers:
            block = layer(block, context, rotary, past_key_values)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(block), past_key_values=past_key_values)


def is_dflash(config: dict) -> bool:
    return ARCHITECTURE in (config.get("architectures") or ())


def load(draft_model: str, draft_tokens, target, hub_kwargs) -> DFlashDrafter:
    """
    The DFlash checkpoint `draft_model` for `target`, or a `ValueError` that says why it does not fit.
    A block may be shorter than the one the drafter was trained with, not longer (section 5 of the paper).
    """
    config = Qwen3Config.from_pretrained(draft_model, **hub_kwargs)
    settings = getattr(config, "dflash_config", None) or {}
    trained, layers, mask = getattr(config, "block_size", None), settings.get("target_layer_ids"), settings.get("mask_token_id")
    if config.model_type != "qwen3" or not trained or not layers or mask is None:
        raise ValueError(f"{draft_model} is not a DFlash drafter for a Qwen3 model: its config lacks "
                         "block_size, target_layer_ids or mask_token_id.")
    goal = target.config
    for name, own, other in (
        ("model type", "qwen3", goal.model_type),
        ("hidden size", config.hidden_size, goal.hidden_size),
        ("vocabulary size", config.vocab_size, goal.vocab_size),
        ("number of target layers", getattr(config, "num_target_layers", None), goal.num_hidden_layers),
    ):
        if own != other:
            raise ValueError(f"The drafter {draft_model} was made for another target: {name} {own}, not {other}.")
    draft_tokens = trained - 1 if draft_tokens is None else draft_tokens
    if not 1 <= draft_tokens < trained:
        raise ValueError(f"draft_tokens must be between 1 and {trained - 1} for {draft_model}, got {draft_tokens}.")
    config.target_layer_ids, config.mask_token_id, config.block_size = list(layers), mask, draft_tokens + 1
    config.tie_word_embeddings = False  # The embedding and the output head are the target's, not in the checkpoint.
    drafter, report = DFlashDrafter.from_pretrained(
        draft_model, config=config, dtype=target.dtype, output_loading_info=True, use_safetensors=True, **hub_kwargs)
    wrong = {kind: sorted(map(str, report[kind])) for kind in ("missing_keys", "unexpected_keys", "mismatched_keys") if report[kind]}
    if wrong:
        raise ValueError(f"The tensors of {draft_model} do not match a DFlash drafter: {wrong}.")
    return drafter.to(target.device).eval()
