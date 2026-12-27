"""
Attention of a batch (SPEC S1.12, #365): every request attends to its own keys only.

transformers puts the requests of a batch behind each other in one row and hides them from each other with a
mask. So each of three requests reads the keys of all three. Here each gets its own part of the row, which
is less work, and the sums of one request do not depend on who else is there.
"""


def attend_to_own_keys() -> None:
    """ Registers it under transformers' name `sdpa`, the only name its batching accepts. Other calls go through as they are. """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    whole = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if not hasattr(whole, "of_all_requests"):
        attention = _by_request(whole)
        attention.of_all_requests = whole
        ALL_ATTENTION_FUNCTIONS["sdpa"] = attention


def _by_request(whole):
    import torch
    from transformers.generation.continuous_batching.cache import PagedAttentionCache

    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        cache, rows = kwargs.get("cache"), kwargs.get("cu_seq_lens_q")
        if not isinstance(cache, PagedAttentionCache) or attention_mask is None or rows is None or len(rows) < 3:
            return whole(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        del kwargs["cache"]
        kind = cache.layer_to_allocator[module.layer_idx].layer_type
        rows, keys = rows.tolist(), kwargs["cu_seq_lens_k"][kind].tolist()
        key, value = cache.update(key_states=key, value_states=value, layer_idx=module.layer_idx, kwargs=kwargs)
        parts = []
        for row, row_end, start, end in zip(rows, rows[1:], keys, keys[1:]):
            # A single row of full attention sees all of its keys. Past a sliding window the mask hides places without one.
            alone = row_end - row == 1 and kind == "full_attention"
            mask = None if alone else attention_mask[..., row:row_end, start:end]
            parts.append(whole(module, query[:, :, row:row_end], key[:, :, start:end], value[:, :, start:end], mask,
                               dropout=dropout, scaling=scaling, is_causal=False)[0])
        padding = query.shape[2] - rows[-1]
        if padding:
            parts.append(parts[0].new_zeros(parts[0].shape[0], padding, *parts[0].shape[2:]))
        return torch.cat(parts, dim=1), None

    return attention
