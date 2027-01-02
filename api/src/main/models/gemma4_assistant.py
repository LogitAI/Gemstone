"""
Gemma 4 (SPEC S1.18, #307): its language model without the vision and audio towers, and its own drafters
(`google/gemma-4-*-it-assistant`). transformers has the models and the drafting loop. This module makes them
work together where the supported releases do not.
"""
import re
import threading
from contextlib import contextmanager

MODEL_TYPES = ("gemma4_assistant", "gemma4_unified_assistant")
# The tensors of the towers and of what joins them to the language model, and where the rest goes without them.
TOWER_PREFIXES = ("model.vision_tower.", "model.audio_tower.", "model.embed_vision.", "model.embed_audio.")
TEXT_KEY_MAPPING = {r"^model\.language_model\.": "model."}
TARGET_MODEL_TYPES = ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")


def is_gemma4_assistant(config: dict) -> bool:
    return config.get("model_type") in MODEL_TYPES


def has_unused_towers(config: dict) -> bool:
    """
    Whether `text_only` leaves towers out. Of the checkpoints that are quantised already, only for Google's own
    (`google/gemma-4-*-qat-mobile-transformers`): settings go by the names of the whole model's modules, and
    these are the ones `_text_quantization` knows how to rename.
    """
    quantization = config.get("quantization_config")
    return (config.get("model_type") == "gemma4" and bool(config.get("text_config"))
            and (not quantization or quantization.get("quant_method") == "gemma"))


def _text_quantization(settings: dict) -> dict:
    """ The settings of a whole model's checkpoint, by the names its modules have in the language model alone. """
    def renamed(pattern):
        return re.sub(r"(model\\?\.)?language_model(\\?\.)", r"model\2", pattern)

    settings = dict(settings)
    if settings.get("module_quant_configs"):
        settings["module_quant_configs"] = {renamed(k): v for k, v in settings["module_quant_configs"].items()}
    if settings.get("modules_to_not_convert"):
        settings["modules_to_not_convert"] = [renamed(name) for name in settings["modules_to_not_convert"]]
    return settings


def text_only(config: dict) -> dict:
    """
    What `from_pretrained` needs besides the name to load a Gemma 4 checkpoint's language model alone, for a
    `config.json` that describes one with vision and audio towers; nothing for any other. Gemstone chats in
    text, and the towers of E2B and E4B take 0.95 GB in the checkpoint's own dtype.
    """
    if not has_unused_towers(config):
        return {}
    from transformers import Gemma4TextConfig

    text = dict(config["text_config"])
    if config.get("quantization_config"):
        text["quantization_config"] = _text_quantization(config["quantization_config"])
    return dict(config=Gemma4TextConfig.from_dict(text), key_mapping=TEXT_KEY_MAPPING)


def _kv_sharing_modes(config) -> list:
    """ Per layer: "reuse" another layer's keys and values, "store" its own for others, or None. """
    own = config.num_hidden_layers - config.num_kv_shared_layers
    modes = [None] * own + ["reuse"] * config.num_kv_shared_layers
    for index, kind in enumerate(config.layer_types[:own]):
        if kind not in config.layer_types[index + 1:own]:
            modes[index] = "store"  # the last of its kind; the drafter reads it even if no layer of the target does
    return modes


def repair_kv_sharing() -> None:
    """
    transformers 5.23.0 cannot build a Gemma 4 assistant, whose layers all reuse the target's keys and
    values, and a target without shared layers gives it none. 5.24.0 repaired both, 5.22 had neither
    fault. Only a class that has the fault is changed, and only for these two cases.
    """
    import transformers

    for name in ("Gemma4TextConfig", "Gemma4UnifiedTextConfig"):
        config_class = getattr(transformers, name, None)
        modes = getattr(config_class, "kv_sharing_modes", None)
        if modes is None:
            continue
        try:
            config_class(num_hidden_layers=2, num_kv_shared_layers=2,
                         layer_types=["sliding_attention", "full_attention"]).kv_sharing_modes
        except ValueError:
            config_class.kv_sharing_modes = property(
                lambda config, modes=modes: modes.fget(config)
                if 0 < config.num_kv_shared_layers < config.num_hidden_layers else _kv_sharing_modes(config))


@contextmanager
def only_accepted_kv(target, assistant):
    """
    While this is open, `assistant` reads the target's keys and values of accepted tokens only.
    `generate` (transformers 5.19 to 5.27) cuts them to the length of the reply, which leaves one rejected
    token at the end, and all of them once a sliding-window layer is full. The reply stays right, as the
    target checks every token, but the drafts start from words that were taken back.

    Only calls of this thread are changed: the compile in the background drafts with the same `assistant`. torch
    enters a hook before it notes that the hook takes `kwargs`, so a call of that thread can come without them.
    """
    whole, own = {}, threading.get_ident()

    def remember(module, args, kwargs, outputs=None):
        if threading.get_ident() != own:
            return
        whole.update(outputs.shared_kv_states)

    def cut(module, args, kwargs=None):
        if threading.get_ident() != own:
            return
        # The drafter works at the position of the newest token, which the target has not read yet.
        accepted = int(kwargs["position_ids"].flatten()[-1])
        rejected = whole["full_attention"][0].shape[2] - accepted  # this kind holds every token read
        kwargs["shared_kv_states"] = {
            kind: tuple(state[:, :, :state.shape[2] - rejected] for state in states) for kind, states in whole.items()}
        return args, kwargs

    hooks = [target.register_forward_hook(remember, with_kwargs=True),
             assistant.register_forward_pre_hook(cut, with_kwargs=True)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        whole.clear()
