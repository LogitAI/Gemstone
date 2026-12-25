"""
The configuration of the block-diffusion assistant (DFlash, arXiv 2602.06036) for Qwen3 (SPEC S1.18, #307).

The names follow transformers' own assistant of this kind, `muse_glimmer_assistant`.
"""
from huggingface_hub.dataclasses import strict
from transformers import Qwen3Config


DFLASH_ARCHITECTURE = "DFlashDraftModel"


@strict
class Qwen3AssistantConfig(Qwen3Config):
    """
    block_size: how many tokens one pass denoises, the last accepted token (the anchor) included.
    mask_token_id: the token that stands for a position to be predicted.
    target_layer_ids: the target's layers, counted from zero, whose hidden states are the context.
    num_target_layers: how many layers the target has.
    """

    model_type = "qwen3_assistant"

    block_size: int = 16
    mask_token_id: int | None = None
    target_layer_ids: list[int] | None = None
    num_target_layers: int | None = None

    @classmethod
    def from_dflash(cls, name: str, config: dict) -> "Qwen3AssistantConfig":
        """ From the config.json of a DFlash checkpoint, which calls itself `qwen3` and nests two of the fields. """
        nested = config.get("dflash_config") or {}
        fields = {**config, **{key: nested.get(key) for key in ("mask_token_id", "target_layer_ids")}}
        if config.get("model_type") != "qwen3" or not all(
                fields.get(key) is not None for key in ("block_size", "mask_token_id", "target_layer_ids")):
            raise ValueError(f"{name} is not a DFlash assistant for a Qwen3 model: its config lacks "
                             "block_size, target_layer_ids or mask_token_id.")
        if set(config.get("layer_types") or ()) - {"full_attention"}:
            raise ValueError(f"{name} has layers without full attention, which Qwen3AssistantModel does not support.")
        for key in ("architectures", "auto_map", "dflash_config", "model_type"):
            fields.pop(key, None)
        # The embedding and the output head are the target's and not in the checkpoint: nothing is tied here.
        return cls.from_dict({**fields, "tie_word_embeddings": False})


def is_dflash(config: dict) -> bool:
    """ Whether a config.json describes a DFlash checkpoint. """
    return DFLASH_ARCHITECTURE in (config.get("architectures") or ())
