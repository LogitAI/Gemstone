"""
Gemma 4's own drafters (`google/gemma-4-*-it-assistant`, SPEC S1.18, #307). transformers has the model and
its drafting loop. This module makes the two work together where the supported releases do not.
"""
from contextlib import contextmanager

MODEL_TYPES = ("gemma4_assistant", "gemma4_unified_assistant")
TARGET_MODEL_TYPES = ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")


def is_gemma4_assistant(config: dict) -> bool:
    return config.get("model_type") in MODEL_TYPES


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
    """
    whole = {}

    def remember(module, args, kwargs, outputs):
        whole.update(outputs.shared_kv_states)

    def cut(module, args, kwargs):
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
