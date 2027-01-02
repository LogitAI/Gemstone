"""
KV caches of the exclusive path (SPEC S1.11): preallocated for the compiled model, growing for the rest,
and one turned into the other when a session changes sides.
"""
from typing import Optional


def cache_argument() -> str:
    """ What `generate` and the models call their KV cache: transformers 5.24.0 renamed it. """
    import transformers
    from packaging.version import Version

    return "cache" if Version(transformers.__version__) >= Version("5.24.0") else "past_key_values"


def _holding(cache) -> list:
    """ The layers that hold keys and values. Those that use another layer's (Gemma 4) hold none. """
    return [layer for layer in getattr(cache, "layers", None) or () if type(layer).__name__ != "DummyLayer"]


def _half_layer():
    """ torchnative's layer that keeps float32 keys and values in float16, or None where torchnative has none. """
    try:
        from torchnative.compile.half import half_layer
    except ImportError:
        return None
    return half_layer()


def _static_layers(cache) -> bool:
    from transformers.cache_utils import StaticLayer

    layers, kinds = _holding(cache), (StaticLayer, _half_layer())
    return bool(layers) and all(type(layer) in kinds for layer in layers)


def takes_static_cache(model) -> bool:
    """ Whether every layer of `model` keeps its whole past in a plain preallocated cache, which can be rewound. """
    try:
        return _static_layers(_new_static(model, 8))
    except Exception:  # an architecture transformers has no static cache for
        return False


def _new_static(model, room: int):
    """
    torchnative's own cache where there is one: it grows with the tokens up to `room`, and a sliding-window
    layer keeps all of them, so that its graphs serve every length and it can be rewound.
    """
    config = model.config.get_text_config(decoder=True)
    try:
        from torchnative.compile import static_cache as new
    except ImportError:
        from transformers.cache_utils import StaticCache as new
    return new(config=config, max_cache_len=room)


def _copy_into(cache, start, length: int, dtype=None):
    """ `dtype`: what the model computes in, for a `start` that may keep it in float16. """
    import torch

    for to, of in zip(_holding(cache), _holding(start)):
        keys, values = of.keys[:, :, :length], of.values[:, :, :length]
        if dtype is not None and type(of) is _half_layer():
            keys, values = keys.to(dtype), values.to(dtype)
        held = keys.shape[-2]
        if held == length and type(to) is not _half_layer():
            to.update(keys, values)
            continue
        # A layer in float16, whose `update` would give all of its room back in float32. Or a sliding-window
        # layer that kept its last tokens only: they go where they belong, and the mask hides what is
        # missing before them.
        to.lazy_initialization(keys, values)
        for whole, last in ((to.keys, keys), (to.values, values)):
            whole.index_copy_(2, torch.arange(length - held, length, device=whole.device), _in_type(last, whole.dtype))
        to.cumulative_length.fill_(length)
        if held < length:
            to.lost, to.window = length - held, of.sliding_window
    return cache


def static_cache(model, room: int, start=None):
    """ A preallocated cache with space for `room` tokens that holds what `start` holds: `start` itself if it will do. """
    if start is not None and _static_layers(start):
        if hasattr(start, "torchnative_most"):  # it grows by itself, up to this
            start.torchnative_most = max(start.torchnative_most, room)
            return start
        if _holding(start)[0].max_cache_len >= room:
            return start
    length = cache_length(start)
    cache = empty_static(model, room, length)
    return _copy_into(cache, start, length) if length else cache


def empty_static(model, room: int, length: int):
    """ An empty preallocated cache for `room` tokens that takes `length` of them without having to grow. """
    cache = _new_static(model, room)
    space = _holding(cache)[0].max_cache_len
    while space < length:
        space *= 2
    for layer in _holding(cache):
        layer.max_cache_len = space  # nothing is allocated yet
    return cache


def has_room(cache, length: int) -> bool:
    """ Whether `length` tokens fit without more memory being allocated by hand. """
    return not _static_layers(cache) or _holding(cache)[0].max_cache_len >= length


def part_of(cache, start: int, end: int) -> list:
    """ The keys and values of these tokens for each layer, None for a layer that has none. They are views. """
    return [None if getattr(layer, "keys", None) is None else (layer.keys[:, :, start:end], layer.values[:, :, start:end])
            for layer in cache.layers]


def part_bytes(cache, length: int) -> int:
    """ Bytes of the keys and values of `length` tokens. """
    return sum(tensor.numel() * tensor.element_size() for of in part_of(cache, 0, length) if of is not None for tensor in of)


def append_parts(cache, parts: list) -> None:
    """ Put `parts` (each as `part_of` gives it) behind what `cache` holds. It has room for them. """
    import torch

    start, static = cache_length(cache), _static_layers(cache)
    for index, first in enumerate(parts[0]):
        if first is None:
            continue
        keys, values = ([part[index][which] for part in parts] for which in (0, 1))
        if not static:
            cache.update(torch.cat(keys, dim=2), torch.cat(values, dim=2), index)
            continue
        layer = cache.layers[index]
        if not layer.is_initialized:
            # In float16 if one of them is, as torchnative turns such a cache over once its graphs are there.
            like = next((i for i, one in enumerate(keys) if one.dtype == torch.float16), 0)
            if type(layer) is _half_layer():
                layer.wide = keys[like].dtype != torch.float16
            layer.lazy_initialization(keys[like], values[like])
        for whole, pieces in ((layer.keys, keys), (layer.values, values)):
            at = start
            for piece in pieces:
                whole.index_copy_(2, torch.arange(at, at + piece.shape[2], device=whole.device), _in_type(piece, whole.dtype))
                at += piece.shape[2]
        layer.cumulative_length.fill_(at)


def _in_type(tensor, dtype):
    import torch

    if tensor.dtype == dtype:
        return tensor
    limit = torch.finfo(dtype)  # a layer in float16: its largest number, not an infinity
    return tensor.clamp(limit.min, limit.max).to(dtype) if limit.bits < torch.finfo(tensor.dtype).bits else tensor.to(dtype)


def reads_first_token_alone(model, cache) -> bool:
    """
    Whether a prompt is faster with its first token in a call of its own: the layers that use another
    layer's keys and values (Gemma 4) are then computed for the prompt's last token only. transformers
    leaves that out for a prompt that starts an empty preallocated cache.
    """
    shared = getattr(model.config.get_text_config(decoder=True), "num_kv_shared_layers", 0)
    return bool(shared) and cache_length(cache) == 0 and _static_layers(cache)


def growing_cache(model, start):
    """ `start` as a `DynamicCache`, for the calls that crop or extend it themselves (drafting). """
    if start is None or not _static_layers(start):
        return start
    from transformers.cache_utils import DynamicCache

    return _copy_into(DynamicCache(config=model.config), start, cache_length(start), model.dtype)


def cache_length(cache) -> int:
    return 0 if cache is None else int(cache.get_seq_length())


def rewind(cache, length: int) -> None:
    """ Keep only the first `length` tokens. """
    if _static_layers(cache):
        # What lies beyond the length is masked, and overwritten by the next tokens.
        for layer in _holding(cache):
            layer.cumulative_length.fill_(length)
    else:
        cache.crop(-(cache_length(cache) - length))


def shorten(cache, length: int) -> None:
    """ `rewind`, and the memory of what was cut off goes back, one layer after the other. """
    import torch

    rewind(cache, length)
    static = _static_layers(cache)
    if static and not hasattr(cache, "torchnative_most"):
        return  # transformers' own has all its memory from the start, and compiled code may hold on to it
    for layer in _holding(cache):
        for name in ("keys", "values"):
            old = getattr(layer, name)
            if static:  # its room stays: the memory behind zeros is taken when something is written there
                new = torch.zeros_like(old)
                new.index_copy_(2, torch.arange(length, device=old.device), old[:, :, :length])
                torch._dynamo.mark_static_address(new)
            else:
                new = old.clone()
            setattr(layer, name, new)
            del old, new


def can_rewind(cache, length: int, all_of_it: bool = False) -> bool:
    """
    Whether `rewind` to `length` leaves every layer what it needs. A sliding-window layer drops the tokens
    that left its window, so once it is full nothing behind them can be brought back. `all_of_it`: whether
    it can be cut anywhere before `length` too, because every layer still has every token.
    """
    removed = cache_length(cache) - length
    for layer in getattr(cache, "layers", ()):
        lost = getattr(layer, "lost", 0)  # by a sliding window, before the cache was preallocated
        if all_of_it and (lost or getattr(layer, "keys", None) is not None and layer.keys.shape[-2] < layer.get_seq_length()):
            return False
        if lost and removed > 0 and lost > max(0, length - layer.window + 1):
            return False
        window = getattr(layer, "sliding_window", None)
        if window and removed > 0 and layer.get_seq_length() >= window and layer.keys.shape[-2] - removed < min(length, window - 1):
            return False
    return True


def stays_whole(model, length: int) -> bool:
    """ Whether a growing cache of `model` can still be cut anywhere once it holds `length` tokens (`can_rewind`). """
    from transformers.cache_utils import DynamicCache

    windows = (getattr(layer, "sliding_window", None) for layer in DynamicCache(config=model.config).layers)
    return all(not window or length < window for window in windows)


def cache_memory_bytes(cache) -> int:
    """ Bytes of the tokens the cache holds. The unused space of a preallocated one is not backed by memory. """
    static, total = _static_layers(cache), 0
    for layer in getattr(cache, "layers", ()) or ():
        for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if tensor is not None and hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
                size = int(tensor.numel() * tensor.element_size())
                total += size * int(layer.cumulative_length) // layer.max_cache_len if static else size
    return total
