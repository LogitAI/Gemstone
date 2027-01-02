"""
Attention of a batch (SPEC S1.12, #365): every request attends to its own keys only, and they lie in one piece.

transformers puts the requests of a batch behind each other in one row and hides them from each other with a
mask. So each of three requests reads the keys of all three. And it keeps the keys and values in pages, which it
copies together for every layer in every step. Here each request has its own part of the row and its own memory,
which grows with it. transformers still decides which requests run and counts their pages.

Two places are changed: `update` of the one paged cache, which hands out the keys by request (`own_parts`), and the
attention function that gets them. Up to transformers 5.23 that function calls `update`, since 5.24 the model does.
"""
import inspect
import logging

logger = logging.getLogger("gemstone.engine")


def attend_to_own_keys(cache, config=None) -> bool:
    """
    From now on the batches on this cache go this way. False where this transformers or the model does not have
    what it takes: then transformers' own attention stays, which gives the same answers, only slower.
    """
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if not _known(cache) or getattr(text, "num_kv_shared_layers", 0):
        logger.warning("Batched requests use transformers' own, slower attention: its paged cache or the model's layers are not as expected.")
        return False
    _register()
    cache.own_keys = {}
    pages = cache.update

    def update(key_states, value_states, layer_idx, kwargs):
        allocator = cache.layer_to_allocator[layer_idx]
        full = allocator.layer_type == "full_attention"
        rows, keys = kwargs["cu_seq_lens_q"].tolist(), kwargs["cu_seq_lens_k"][allocator.layer_type].tolist()
        if full:
            own = cache.own_keys.setdefault(layer_idx, _OwnKeys(allocator))
            read, write = kwargs["read_index"][allocator.index], kwargs["write_index"][allocator.index]
        else:  # past a sliding window the mask hides places without a token, so these stay as they are
            key_states, value_states = pages(key_states, value_states, layer_idx, kwargs)
        parts = kwargs["own_parts"] = []
        for row, row_end, start, end in zip(rows, rows[1:], keys, keys[1:]):
            if full:
                past = (end - start) - (row_end - row)
                place = int(read[start] if past else write[row])
                pair = own.add(place, past, key_states[:, :, row:row_end], value_states[:, :, row:row_end])
            else:
                pair = key_states[:, :, start:end], value_states[:, :, start:end]
            sees_all = full and row_end - row == 1  # no mask needed
            parts.append((slice(row, row_end), None if sees_all else slice(start, end), *pair))
        return key_states, value_states

    cache.update = update
    return True


def forget(cache) -> None:
    """ Frees the keys and values of a batch that has ended. """
    if getattr(cache, "own_keys", None):
        cache.own_keys = {}


def _known(cache) -> bool:
    layers, update = getattr(cache, "layer_to_allocator", None), getattr(cache, "update", None)
    if not isinstance(layers, dict) or not layers or update is None:
        return False
    if list(inspect.signature(update).parameters) != ["key_states", "value_states", "layer_idx", "kwargs"]:
        return False
    kinds = dict(block_table=dict, block_physical_stride=int, index=int, layer_type=str)
    return all(isinstance(getattr(one, name, None), kind) for one in layers.values() for name, kind in kinds.items())


def _room(tokens: int) -> int:
    """ For how many tokens a request gets memory: a quarter more than it has, so that not every token needs new memory. """
    return -(-(tokens + tokens // 4) // 64) * 64


class _OwnKeys:
    """ The keys and values of one layer, by request. A request goes by the place of its first token in transformers' pages. """

    def __init__(self, allocator):
        self.allocator, self.held = allocator, {}

    def add(self, place: int, past: int, key, value):
        if past == 0:
            running = {blocks[0] * self.allocator.block_physical_stride for blocks in self.allocator.block_table.values() if blocks}
            self.held = {at: kept for at, kept in self.held.items() if at in running and at != place}
        pair, length = self.held.get(place, (None, 0))
        if length != past:  # an answer from the wrong keys would look like any other
            raise RuntimeError(f"a batched request has {past} tokens in the cache, but the keys of {length} are here")
        total = past + key.shape[2]
        if pair is None or pair[0].shape[2] < total:
            grown = tuple(new.new_empty((1, new.shape[1], _room(total), new.shape[3])) for new in (key, value))
            if pair is not None:
                for new, old in zip(grown, pair):
                    new[:, :, :past] = old[:, :, :past]
            pair = grown
        for kept, new in zip(pair, (key, value)):
            kept[:, :, past:total] = new
        self.held[place] = pair, total
        return pair[0][:, :, :total], pair[1][:, :, :total]


def _register() -> None:
    """ Under transformers' name `sdpa`, the only name its batching accepts. A call without a batch goes through as it is. """
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    whole = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if hasattr(whole, "of_all_requests"):
        return

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if hasattr(kwargs.get("cache"), "own_keys"):  # up to transformers 5.23
            key, value = kwargs.pop("cache").update(key, value, module.layer_idx, kwargs)
        parts = kwargs.pop("own_parts", None)
        if parts is None:
            return whole(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        out = [whole(module, query[:, :, rows], own_key, own_value, None if keys is None else attention_mask[..., rows, keys],
                     dropout=dropout, scaling=scaling, is_causal=False)[0] for rows, keys, own_key, own_value in parts]
        padding = query.shape[2] - parts[-1][0].stop
        if padding:
            out.append(out[0].new_zeros(out[0].shape[0], padding, *out[0].shape[2:]))
        return torch.cat(out, dim=1), None

    attention.of_all_requests = whole
    # As transformers' own function and not as a user's (`ALL_ATTENTION_FUNCTIONS["sdpa"] = ...`): beside one of those
    # torchnative keeps no compiled graphs, and every start would compile again. Without a batch this one is transformers'.
    type(ALL_ATTENTION_FUNCTIONS).register("sdpa", attention)
