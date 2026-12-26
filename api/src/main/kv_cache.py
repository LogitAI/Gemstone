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


def _static_layers(cache) -> bool:
    from transformers.cache_utils import StaticLayer

    layers = getattr(cache, "layers", None) or ()
    return bool(layers) and all(type(layer) is StaticLayer for layer in layers)


def takes_static_cache(model) -> bool:
    """ Whether every layer of `model` keeps its whole past in a plain preallocated cache, which can be rewound. """
    try:
        return _static_layers(_new_static(model, 8))
    except Exception:  # an architecture transformers has no static cache for
        return False


def _new_static(model, room: int):
    from transformers.cache_utils import StaticCache

    return StaticCache(config=model.config.get_text_config(decoder=True), max_cache_len=room)


def _copy_into(cache, start, length: int):
    for to, of in zip(cache.layers, start.layers):
        to.update(of.keys[:, :, :length], of.values[:, :, :length])
    return cache


def static_cache(model, room: int, start=None):
    """ A preallocated cache with space for `room` tokens that holds what `start` holds: `start` itself if it will do. """
    if start is not None and _static_layers(start) and start.layers[0].max_cache_len >= room:
        return start
    cache = _new_static(model, room)
    length = cache_length(start)
    return _copy_into(cache, start, length) if length else cache


def growing_cache(model, start):
    """ `start` as a `DynamicCache`, for the calls that crop or extend it themselves (drafting). """
    if start is None or not _static_layers(start):
        return start
    from transformers.cache_utils import DynamicCache

    return _copy_into(DynamicCache(config=model.config), start, cache_length(start))


def cache_length(cache) -> int:
    return 0 if cache is None else int(cache.get_seq_length())


def rewind(cache, length: int) -> None:
    """ Keep only the first `length` tokens. """
    if _static_layers(cache):
        # What lies beyond the length is masked, and overwritten by the next tokens.
        for layer in cache.layers:
            layer.cumulative_length.fill_(length)
    else:
        cache.crop(-(cache_length(cache) - length))


def can_rewind(cache, length: int) -> bool:
    """
    Whether `rewind` to `length` leaves every layer what it needs. A sliding-window layer drops the tokens
    that left its window, so once it is full nothing behind them can be brought back.
    """
    removed = cache_length(cache) - length
    for layer in getattr(cache, "layers", ()):
        window = getattr(layer, "sliding_window", None)
        if window and removed > 0 and layer.get_seq_length() >= window and layer.keys.shape[-2] - removed < min(length, window - 1):
            return False
    return True


def cache_memory_bytes(cache) -> int:
    """ Bytes of the tokens the cache holds. The unused space of a preallocated one is not backed by memory. """
    static, total = _static_layers(cache), 0
    for layer in getattr(cache, "layers", ()) or ():
        for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if tensor is not None and hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
                size = int(tensor.numel() * tensor.element_size())
                total += size * int(layer.cumulative_length) // layer.max_cache_len if static else size
    return total
