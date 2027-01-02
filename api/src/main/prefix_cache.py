"""
The beginning of a prompt that an earlier request already read (SPEC S1.12). A harness sends its instructions, its
tools and the whole history again with every request, so most of a prompt is one the model has read before.

Which harness sent it does not matter: only tokens are compared. An answer must not depend on earlier requests, and
the last bits of a key or value depend on how many tokens were read together. So the exclusive path reads every long
prompt it may keep in parts of `PART` tokens, whether or not an earlier one is there, and goes on from the end of such a
part. What follows is then computed exactly as without it. The tokens of an answer were read one by one, so they are
never reused.

What was read is a tree whose nodes are parts: prompts that begin the same share its nodes up to where they differ. The
keys and values of a node lie in one of two places. A conversation that only goes on keeps its whole cache, and its
nodes are pieces of that, so nothing is copied for it. Where another prompt branches off, the pieces that leave the
cache get memory of their own.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import threading

from .kv_cache import append_parts, cache_length, cache_memory_bytes, can_rewind, has_room, part_bytes, part_of, rewind, shorten

PART = 512  # tokens read together. Smaller: less is read again after a change. Larger: a little faster to read.
PHONE_FLOOR = 1_000_000_000  # a phone with less memory available than this keeps no prompt (agent proposal)

SPARE = 1_000_000_000  # left free beside a cache that is made larger only to be kept (agent proposal)


def parts(start: int, length: int) -> range:
    """ Where the parts of a prompt of `length` tokens end, from `start` on. Its last tokens are not a part. """
    return range(start + PART, length, PART)


@dataclass(eq=False)
class _Whole:
    """ A cache as the model uses it. Its nodes are the pieces of it that the tree has. """
    cache: Any
    nodes: List["_Node"] = field(default_factory=list)
    lent: bool = False  # a request goes on in it
    gaps: set = field(default_factory=set)  # the depths of the parts that came from a file without their sliding layers
    memory_bytes: int = 0


@dataclass(eq=False)
class _Node:
    """ The `depth`-th part of a prompt. The root of a client has depth -1 and no keys or values. """
    depth: int = -1
    token_ids: tuple = ()
    parent: Optional["_Node"] = None
    children: Dict[tuple, "_Node"] = field(default_factory=dict)
    whole: Optional[_Whole] = None  # where its keys and values are, or they are its own:
    own: Any = None  # one (keys, values) for each layer, None for a layer that has none
    memory_bytes: int = 0
    used: int = 0
    gap: bool = False  # its sliding layers hold zeros: good only for tokens whose window does not reach it

    @property
    def part(self):
        return self.own if self.whole is None else part_of(self.whole.cache, self.depth * PART, (self.depth + 1) * PART)

    def leave(self) -> None:
        """ Its keys and values get memory of their own. """
        self.own = [None if of is None else tuple(tensor.clone() for tensor in of) for of in self.part]
        self.whole = None


class PrefixCaches:
    """
    What one engine keeps. `owner` stands for the client's API key: a tree serves only requests with the same one,
    or a client could find out by the time an answer takes what another one sent. `budget` is the memory of all
    trees together; the ends of the branches that were not used for the longest time make room.
    """

    def __init__(self, budget: int, disk=None):
        self.budget = budget
        self.disk = disk  # a `PromptDisk`, or None
        self.window_parts = 0  # in how many parts before a token a sliding layer looks
        self._useless: set = set()  # files that gave nothing longer, as they do not fit the budget
        self._lock = threading.RLock()
        self._clock = 0
        self._roots: Dict[tuple, _Node] = {}
        self._wholes: List[_Whole] = []

    @property
    def on(self) -> bool:
        return self.budget > 0

    def take(self, owner: str, token_ids: List[int], compiled: bool, new: Callable[[int], Any]) -> tuple:
        """
        A cache with the longest beginning of `token_ids` that was kept, in whole parts, and how many tokens it
        holds; or (None, 0). The tree keeps what it has, and another request may take the same meanwhile. `keep` or
        `drop` has to follow. `new` makes an empty cache with room for so many tokens.
        """
        with self._lock:
            if self.disk is not None:
                self._from_disk(owner, token_ids, compiled)
            path = self._usable(owner, token_ids, compiled)
            if not path:
                return None, 0
            length = len(path) * PART
            whole = path[0].whole
            if whole is not None and not whole.lent and has_room(whole.cache, length):
                stay = 0
                while stay < len(path) and path[stay].whole is whole:
                    stay += 1
                for node in whole.nodes:
                    if node not in path[:stay]:  # the tokens to come will be written there
                        node.leave()
                whole.nodes = path[:stay]
                if cache_length(whole.cache) > stay * PART:
                    rewind(whole.cache, stay * PART)
            else:
                whole, stay = _Whole(new(length)), 0
                self._wholes.append(whole)
            whole.lent = True
            whole.gaps = {depth for depth in whole.gaps if depth < stay} | {node.depth for node in path[stay:] if node.gap}
            if stay < len(path):
                try:
                    append_parts(whole.cache, [node.part for node in path[stay:]])
                except BaseException:  # no memory, for one
                    self.drop(whole.cache)
                    raise
            self._settle(whole, path)
            whole.memory_bytes = cache_memory_bytes(whole.cache)
            self._make_room()
            return whole.cache, length

    def keep(self, owner: str, token_ids: List[int], compiled: bool, cache, taken=None) -> None:
        """
        `token_ids`: those `cache` begins with that were read in whole parts. `taken`: what `take` gave for it, if it
        gave something; the model may have gone on in a larger copy.
        """
        size, length = cache_memory_bytes(cache), len(token_ids) // PART * PART
        if not length or not size or not self.on or cache_length(cache) < length or not can_rewind(cache, length, all_of_it=True) \
                or _phone_is_short():
            self.drop(taken)
            return
        with self._lock:
            whole = next((one for one in self._wholes if one.cache is taken), None) if taken is not None else None
            if whole is None:
                whole = _Whole(cache)
                self._wholes.append(whole)
            whole.cache, whole.lent, whole.memory_bytes = cache, False, size
            node = self._roots.setdefault((owner, compiled), _Node())
            path = self._path(node, token_ids, length)
            node = path[-1] if path else node
            for start in range(len(path) * PART, length, PART):
                ids = tuple(token_ids[start:start + PART])
                node.children[ids] = node = _Node(node.depth + 1, ids, node, memory_bytes=part_bytes(cache, PART))
                path.append(node)
            self._settle(whole, path)
            self._make_room()

    def _from_disk(self, owner: str, token_ids: List[int], compiled: bool) -> None:
        """ The nodes of a longer beginning than the tree has, from its file. `take` puts them into a cache. """
        had = len(self._usable(owner, token_ids, compiled))
        found = self.disk.find(owner, compiled, token_ids[:-1], PART, had)
        if found is None or found in self._useless:
            return
        kept = self.disk.read(found)
        sizes = [sum(tensor.numel() * tensor.element_size() for of in own if of is not None for tensor in of) for own, _ in kept or ()]
        if sum(sizes) <= self.budget:
            node = self._roots.setdefault((owner, compiled), _Node())
            for index, (own, gap) in enumerate(kept or ()):
                ids = tuple(token_ids[index * PART:(index + 1) * PART])
                child = node.children.get(ids)
                if child is None:
                    child = node.children[ids] = _Node(index, ids, node, own=own, memory_bytes=sizes[index], gap=gap)
                elif child.gap and not gap and child.whole is None:
                    child.own, child.gap = own, False
                node = child
        if len(self._usable(owner, token_ids, compiled)) <= had:
            self._useless.add(found)

    def _usable(self, owner: str, token_ids: List[int], compiled: bool) -> List[_Node]:
        """ The longest path after which no window reaches a gap. """
        path = self._path(self._roots.get((owner, compiled)), token_ids, len(token_ids) - 1)
        while any(node.gap for node in path[max(0, len(path) - self.window_parts):]):
            path.pop()
        return path

    def piece(self, owner: str, token_ids: List[int], compiled: bool, index: int) -> Optional[list]:
        """ The keys and values of one part, copied, or None when the tree has it no more or not all of it. """
        with self._lock:
            path = self._path(self._roots.get((owner, compiled)), token_ids, (index + 1) * PART)
            if len(path) <= index or path[index].gap:
                return None
            return [None if of is None else tuple(tensor.detach().clone() for tensor in of) for of in path[index].part]

    def drop(self, cache) -> None:
        """ Forget what lies in a cache that `take` gave, after a failure. """
        with self._lock:
            whole = next((one for one in self._wholes if one.cache is cache), None) if cache is not None else None
            if whole is not None:
                for node in whole.nodes[:1]:
                    self._remove(node)
                self._wholes = [one for one in self._wholes if one is not whole]

    def clear(self) -> None:
        with self._lock:
            self._roots.clear()
            self._wholes.clear()

    @property
    def memory_bytes(self) -> int:
        with self._lock:
            return self._memory()

    def _path(self, node: Optional[_Node], token_ids: List[int], length: int) -> List[_Node]:
        path = []
        for start in range(0, length - PART + 1, PART):
            node = node.children.get(tuple(token_ids[start:start + PART])) if node is not None else None
            if node is None:
                break
            path.append(node)
        return path

    def _settle(self, whole: _Whole, path: List[_Node]) -> None:
        """ The nodes of `path` are pieces of `whole` from now on. A cache that loses its beginning by that is given up. """
        self._clock += 1
        for node in path:
            node.used = self._clock
            if node.whole is not whole:
                before, node.whole, node.own = node.whole, whole, None
                node.gap = node.depth in whole.gaps
                if before is not None:
                    before.nodes.remove(node)
        whole.nodes = list(path)
        for other in self._wholes[:]:
            if other is not whole and not other.lent and (not other.nodes or other.nodes[0].depth):
                for node in other.nodes:
                    node.leave()
                self._wholes.remove(other)

    def _nodes(self) -> List[_Node]:
        found, todo = [], list(self._roots.values())
        while todo:
            node = todo.pop()
            todo += node.children.values()
            found.append(node)
        return [node for node in found if node.parent is not None]

    def _memory(self) -> int:
        return sum(one.memory_bytes for one in self._wholes) + sum(node.memory_bytes for node in self._nodes() if node.own is not None)

    def _make_room(self) -> None:
        cut = []
        while self._memory() > self.budget:
            ends = [node for node in self._nodes() if not node.children and not (node.whole is not None and node.whole.lent)]
            if not ends:
                break
            node = min(ends, key=lambda one: one.used)
            whole = node.whole
            self._remove(node)
            if whole is not None and whole.nodes:
                whole.memory_bytes = min(whole.memory_bytes, (whole.nodes[-1].depth + 1) * node.memory_bytes)
                cut.append(whole)
        for whole in self._wholes:
            if whole in cut:
                shorten(whole.cache, (whole.nodes[-1].depth + 1) * PART)
        self._roots = {key: root for key, root in self._roots.items() if root.children}

    def _remove(self, node: _Node) -> None:
        """ `node` and what follows it. """
        del node.parent.children[node.token_ids]
        todo = [node]
        while todo:
            node = todo.pop()
            todo += node.children.values()
            if node.whole is not None:
                node.whole.nodes.remove(node)
                if not node.whole.nodes and not node.whole.lent:
                    self._wholes.remove(node.whole)


def _phone_is_short() -> bool:
    from .registry import available_memory, on_phone

    available = available_memory() if on_phone() else None
    return available is not None and available < PHONE_FLOOR


def new_cache(model):
    """ An empty growing cache, as `generate` makes one. """
    from transformers.cache_utils import DynamicCache

    return DynamicCache(config=model.config)
