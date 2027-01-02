"""
The beginning of a prompt that an earlier request already read (SPEC S1.12). A harness sends its instructions, its
tools and the whole history again with every request, so most of a prompt is one the model has read before.

Which harness sent it does not matter: only tokens are compared. An answer must not depend on earlier requests, and
the last bits of a key or value depend on how many tokens were read together. So the exclusive path reads every long
prompt it may keep in parts of `PART` tokens, whether or not an earlier one is there, and a kept cache is cut back to the end of such a
part. What follows is then computed exactly as without it. The tokens of an answer were read one by one, so they are
never reused.
"""
from dataclasses import dataclass
from typing import Any, List, Optional
import threading

from .kv_cache import cache_length, cache_memory_bytes, can_rewind, rewind, shorten

PART = 512  # tokens read together. Smaller: less is read again after a change. Larger: a little faster to read.
MOST = 4  # caches of one engine: a harness asks small questions beside its long conversation
PHONE_FLOOR = 1_000_000_000  # a phone with less memory available than this keeps no prompt (agent proposal)

SPARE = 1_000_000_000  # left free beside a cache that is made larger only to be kept (agent proposal)


def parts(start: int, length: int) -> range:
    """ Where the parts of a prompt of `length` tokens end, from `start` on. Its last tokens are not a part. """
    return range(start + PART, length, PART)


@dataclass
class _Kept:
    owner: str
    compiled: bool  # a compiled model may keep its cache in another precision
    token_ids: List[int]  # whole parts only
    cache: Any
    memory_bytes: int


class PrefixCaches:
    """
    The caches one engine keeps, the oldest first. `owner` stands for the client's API key: a cache serves only
    requests with the same one, or a client could find out by the time an answer takes what another one sent.
    """

    def __init__(self, budget: int, most: int = MOST):
        self.budget, self.most = budget, most
        self._lock = threading.Lock()
        self._kept: List[_Kept] = []

    @property
    def on(self) -> bool:
        return self.budget > 0 and self.most > 0

    def take(self, owner: str, token_ids: List[int], compiled: bool) -> tuple:
        """
        The cache that covers most of `token_ids`, cut back to whole parts, and how many tokens it holds; or
        (None, 0). It leaves the pool, and `keep` brings it back. The cache itself says whether it can be cut
        (`can_rewind`): one that can only be continued from its end is not reused.
        """
        with self._lock:
            best, most = None, 0
            for one in self._kept:
                if one.owner != owner or one.compiled != compiled:
                    continue
                length = 0
                for end in range(PART, min(len(one.token_ids), len(token_ids) - 1) + 1, PART):
                    if one.token_ids[end - PART:end] != token_ids[end - PART:end]:
                        break
                    length = end
                if length > most and can_rewind(one.cache, length):
                    best, most = one, length
            if best is None:
                return None, 0
            self._kept.remove(best)
        if cache_length(best.cache) > most:
            rewind(best.cache, most)
        return best.cache, most

    def keep(self, owner: str, token_ids: List[int], compiled: bool, cache) -> None:
        """ `token_ids`: those `cache` begins with that were read in whole parts. The oldest caches make room. """
        size, held = cache_memory_bytes(cache), cache_length(cache)
        if not token_ids or held < len(token_ids) or not self.on or not size or _phone_is_short():
            return
        if size > self.budget:  # its beginning, where the instructions and the tools are
            length = min(len(token_ids), held * self.budget // size) // PART * PART
            if not length or not can_rewind(cache, length):
                return
            shorten(cache, length)
            token_ids, size = token_ids[:length], cache_memory_bytes(cache)
        with self._lock:
            self._kept.append(_Kept(owner, compiled, list(token_ids), cache, size))
            while len(self._kept) > self.most or len(self._kept) > 1 and sum(one.memory_bytes for one in self._kept) > self.budget:
                self._kept.pop(0)

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()

    @property
    def memory_bytes(self) -> int:
        with self._lock:
            return sum(one.memory_bytes for one in self._kept)


def _phone_is_short() -> bool:
    from .registry import available_memory, on_phone

    available = available_memory() if on_phone() else None
    return available is not None and available < PHONE_FLOOR


def new_cache(model):
    """ An empty growing cache, as `generate` makes one. """
    from transformers.cache_utils import DynamicCache

    return DynamicCache(config=model.config)
