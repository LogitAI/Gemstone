"""
The block-diffusion assistant of DFlash (arXiv 2602.06036) for a Qwen3 target (SPEC S1.18, #307).

Written from the paper, the checkpoint's config and its tensor names, on top of transformers' Qwen3 classes.
The names of classes and arguments follow transformers' own assistant of this kind, `muse_glimmer_assistant`.
A checkpoint's Python files are never downloaded or run. transformers' `generate(speculation_type="dflash")`
owns the loop (`DFlashTokenCandidateGenerator`): it embeds the block with the target's embedding, passes the
target's hidden states, applies the target's output head and verifies the block.

A block is the last accepted token followed by mask tokens. One forward pass predicts all of the masked ones:
they attend to each other in both directions and to every accepted token before the block. Those accepted
tokens are not read as tokens: the hidden states the target had for them, joined and projected once, are
extra keys and values in every layer, and stay in the assistant's KV cache (`DFlashCache`).
"""
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention, Qwen3DecoderLayer, Qwen3PreTrainedModel, Qwen3RMSNorm, Qwen3RotaryEmbedding,
    eager_attention_forward, rotate_half,
)

from ...kv_cache import cache_argument
from .configuration_qwen3_assistant import Qwen3AssistantConfig


# A DFlash checkpoint's tensor names -> ours, for `from_pretrained(key_mapping=)`.
DFLASH_KEY_MAPPING = {r"^fc\.": "encoder.fc.", r"^hidden_norm\.": "encoder.output_norm_enc."}


class Qwen3AssistantAttention(Qwen3Attention):
    """ The block's queries over the keys and values of the context and of the block itself. """

    def __init__(self, config: Qwen3AssistantConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.is_causal = False  # the block sees itself both ways

    def forward(self, hidden_states, context_hidden_states, position_embeddings, attention_mask=None,
                **kwargs):
        cache = kwargs.pop(cache_argument(), None)

        def heads(projected):
            return projected.unflatten(-1, (-1, self.head_dim))

        length = hidden_states.shape[1]
        cos, sin = (table.unsqueeze(1) for table in position_embeddings)
        both = torch.cat([context_hidden_states, hidden_states], dim=1)
        query = self.q_norm(heads(self.q_proj(hidden_states))).transpose(1, 2)
        key = self.k_norm(heads(self.k_proj(both))).transpose(1, 2)
        value = heads(self.v_proj(both)).transpose(1, 2)
        query = query * cos[:, :, -length:] + rotate_half(query) * sin[:, :, -length:]
        key = key * cos + rotate_half(key) * sin
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        attn_output, attn_weights = attend(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(attn_output.flatten(2)), attn_weights


class Qwen3AssistantDecoderLayer(Qwen3DecoderLayer):
    """ Qwen3's layer around the attention above; its forward hands `context_hidden_states` on to it. """

    def __init__(self, config: Qwen3AssistantConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = Qwen3AssistantAttention(config, layer_idx)


class Qwen3AssistantPreTrainedModel(Qwen3PreTrainedModel):
    config: Qwen3AssistantConfig
    config_class = Qwen3AssistantConfig
    main_input_name = "noise_embeds"
    _no_split_modules = ["Qwen3AssistantDecoderLayer"]
    _can_record_outputs = {"hidden_states": Qwen3AssistantDecoderLayer, "attentions": Qwen3AssistantAttention}


class Qwen3AssistantContextProjection(nn.Module):
    """ The target's joined hidden states -> the assistant's width. """

    def __init__(self, config: Qwen3AssistantConfig):
        super().__init__()
        self.fc = nn.Linear(len(config.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.output_norm_enc = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, context_hidden_states):
        return self.output_norm_enc(self.fc(context_hidden_states))


class Qwen3AssistantModel(Qwen3AssistantPreTrainedModel):
    def __init__(self, config: Qwen3AssistantConfig):
        super().__init__(config)
        self.encoder = Qwen3AssistantContextProjection(config)
        self.layers = nn.ModuleList(Qwen3AssistantDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.post_init()

    def forward(self, noise_embeds, context_hidden_states, attention_mask=None, position_ids=None,
                **kwargs):
        """
        `noise_embeds` are the block's embeddings, `context_hidden_states` the target's hidden states of the
        tokens accepted since the last call, joined along the last dimension. `position_ids` are those tokens'
        positions in the sequence followed by the block's, which go on from there (the anchor comes right after
        the last accepted token). With a reused session cache the target reads only the new tokens, so there are
        more positions than hidden states: the last ones belong to them. `attention_mask` is not needed and not
        read: `generate` drafts for one sequence without padding, and every position the cache holds is visible.
        The KV cache comes under transformers' own name for it (`cache_argument`).
        """
        cache = kwargs.pop(cache_argument(), None)
        context_hidden_states = self.encoder(context_hidden_states.to(noise_embeds.dtype))
        length = context_hidden_states.shape[1] + noise_embeds.shape[1]
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(seen, seen + length, device=noise_embeds.device)[None]
        position_embeddings = self.rotary_emb(noise_embeds, position_ids[:, -length:])
        hidden_states = noise_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states, context_hidden_states=context_hidden_states, position_embeddings=position_embeddings,
                **{cache_argument(): cache}, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), **{cache_argument(): cache})
