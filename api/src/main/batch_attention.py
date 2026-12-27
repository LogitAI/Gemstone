"""
Attention of a batch (SPEC S1.12, #365): every request attends to its own keys only, and they lie in one piece.

transformers puts the requests of a batch behind each other in one row and hides them from each other with a
mask. So each of three requests reads the keys of all three. And it keeps the keys and values in pages, which it
copies together for every layer in every step. Here each request has its own part of the row and its own memory,
which grows with it. transformers still decides which requests run and counts their pages.
"""
STEP = 512  # tokens by which the memory of a request grows


def attend_to_own_keys() -> None:
    """ Registers it under transformers' name `sdpa`, the only name its batching accepts. Other calls go through as they are. """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    whole = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if not hasattr(whole, "of_all_requests"):
        attention = _by_request(whole)
        attention.of_all_requests = whole
        ALL_ATTENTION_FUNCTIONS["sdpa"] = attention


def forget(cache) -> None:
    """ Frees the keys and values of a batch that has ended. """
    cache.__dict__.pop("own_keys", None)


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
            room = -(-total // STEP) * STEP
            grown = tuple(new.new_empty((1, new.shape[1], room, new.shape[3])) for new in (key, value))
            if pair is not None:
                for new, old in zip(grown, pair):
                    new[:, :, :past] = old[:, :, :past]
            pair = grown
        for kept, new in zip(pair, (key, value)):
            kept[:, :, past:total] = new
        self.held[place] = pair, total
        return pair[0][:, :, :total], pair[1][:, :, :total]


def _by_request(whole):
    import torch
    from transformers.generation.continuous_batching.cache import PagedAttentionCache

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        cache, rows = kwargs.get("cache"), kwargs.get("cu_seq_lens_q")
        if not isinstance(cache, PagedAttentionCache) or attention_mask is None or rows is None:
            return whole(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        allocator = cache.layer_to_allocator[module.layer_idx]
        full = allocator.layer_type == "full_attention"
        rows, keys = rows.tolist(), kwargs["cu_seq_lens_k"][allocator.layer_type].tolist()
        if full:
            own = cache.__dict__.setdefault("own_keys", {}).setdefault(module.layer_idx, _OwnKeys(allocator))
            read, write = kwargs["read_index"][allocator.index], kwargs["write_index"][allocator.index]
        else:  # past a sliding window the mask hides places without a token, so these stay as they are
            del kwargs["cache"]
            key, value = cache.update(key_states=key, value_states=value, layer_idx=module.layer_idx, kwargs=kwargs)
        parts = []
        for row, row_end, start, end in zip(rows, rows[1:], keys, keys[1:]):
            if full:
                past = (end - start) - (row_end - row)
                place = int(read[start] if past else write[row])
                own_key, own_value = own.add(place, past, key[:, :, row:row_end], value[:, :, row:row_end])
            else:
                own_key, own_value = key[:, :, start:end], value[:, :, start:end]
            mask = None if full and row_end - row == 1 else attention_mask[..., row:row_end, start:end]  # one row sees all
            parts.append(whole(module, query[:, :, row:row_end], own_key, own_value, mask,
                               dropout=dropout, scaling=scaling, is_causal=False)[0])
        padding = query.shape[2] - rows[-1]
        if padding:
            parts.append(parts[0].new_zeros(parts[0].shape[0], padding, *parts[0].shape[2:]))
        return torch.cat(parts, dim=1), None

    return attention
