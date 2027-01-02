"""
The fixed beginning of prompts on disk, so that a server that was just started does not read a harness's instructions and
tools again (SPEC S1.12, `docs/serving/prompt-on-disk.md`). The files hold keys and values in whole parts, as the tree of
`prefix_cache.py` has them, and no text and no tokens. That is no encryption: with the model, much of the text could be worked
out from them, so they are treated like the text itself.

What may be written is decided by `Beginnings`: only what comes before the talk, and only once two talks with different first
questions had it. A file is found by a name made of everything its contents depend on. So one that does not fit is not found,
and one that is damaged is deleted and the prompt read as without it.
"""
from typing import Callable, Dict, Iterator, List, Optional, Tuple
import hashlib
import json
import logging
import math
import os
import shutil
import struct
import tempfile
import time

logger = logging.getLogger("gemstone.prompts")

FORMAT = 2
MAGIC = b"gemstone prompt\n"
UNUSED = 30 * 24 * 3600.0  # seconds after which a file nobody used is deleted (owner, 2027-01-02)
LEAVE_FREE = 10_000_000_000  # nothing is written when less would stay free on the disk (agent proposal)
REMEMBERED = 64  # beginnings whose first questions are remembered

SIZES = {"float32": 4, "float16": 2}  # the types that are written, and their bytes

Part = List[Optional[tuple]]  # one (keys, values) for each layer, None for a layer that has none


class Beginnings:
    """ Which beginnings of a client two different talks had. In memory only, as hashes. """

    def __init__(self):
        self._first: Dict[bytes, bytes] = {}

    def twice(self, owner: str, token_ids: List[int], question: str) -> bool:
        """ Whether another talk of `owner` began with the same `token_ids` and then asked something else. """
        key, asked = _digest(owner, token_ids).digest(), hashlib.sha256(question.encode("utf-8", "surrogatepass")).digest()
        first = self._first.pop(key, asked)
        self._first[key] = first  # the last used is the last
        while len(self._first) > REMEMBERED:
            del self._first[next(iter(self._first))]
        return first != asked


class PromptDisk:
    """
    The files of one model. `identity`: what the keys and values depend on beside the tokens (the weights, their
    format, the versions). `limit` says the most bytes of all files together, 0 while the files are turned off; the
    longest unused go first. At a start the files of every model that nobody used are deleted.
    """

    def __init__(self, folder: str, limit: Callable[[], int], identity: str):
        self.folder, self.limit, self.identity = folder, limit, identity
        for path, _, used in files_in(os.path.dirname(folder), deep=True):
            # An hour: another server may be writing it. Older, it is the rest of a write that was cut off.
            if _is_ours(path) and time.time() - used > (UNUSED if path.endswith(".kv") else 3600.0):
                _delete(path)

    @property
    def on(self) -> bool:
        return self.limit() > 0

    def find(self, owner: str, compiled: bool, token_ids: List[int], part: int, more_than: int) -> Optional[str]:
        """ The file with the longest beginning of `token_ids`, if it has more than `more_than` parts. """
        names = {os.path.basename(path): path for path, _, _ in files_in(self.folder)} if self.on else {}
        found = None
        if names:
            for count, name in self._names(owner, compiled, token_ids, part):
                if count > more_than and name in names:
                    found = names[name]
        return found

    def has(self, owner: str, compiled: bool, token_ids: List[int], part: int) -> bool:
        """ Whether all whole parts of `token_ids` are in one file. """
        return self.find(owner, compiled, token_ids, part, len(token_ids) // part - 1) is not None

    def read(self, path: str) -> Optional[List[Tuple[Part, bool]]]:
        """
        The parts in `path`, each with whether its sliding layers are missing and hold zeros instead; or None (and no
        file any more) when it is damaged.
        """
        try:
            with open(path, "rb") as file:
                parts = _read(file, os.path.getsize(path))
            os.utime(path)
            return parts
        except FileNotFoundError:
            return None
        except Exception as e:  # whatever it is, the request goes on without the file
            logger.warning("A kept beginning of a prompt was not readable and is deleted: %s", e)
            _delete(path)
            return None

    def write(self, owner: str, compiled: bool, token_ids: List[int], part: int, piece: Callable[[int], Optional[Part]],
              sliding: Tuple[int, ...] = (), window_parts: int = 0) -> bool:
        """
        Write the whole parts of `token_ids`. `piece` gives the keys and values of one part, or None when the tree
        has it no more; then nothing is kept. Of the `sliding` layers only the last `window_parts` parts are written: no
        token after them looks further back. Returns whether there is a file now.
        """
        count = len(token_ids) // part
        name = dict((n, name) for n, name in self._names(owner, compiled, token_ids, part)).get(count)
        if name is None:
            return False
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix="writing-", dir=self.folder)  # readable by the user only
        try:
            with os.fdopen(handle, "wb") as file:
                size = _write(file, count, piece, self._may_take, sliding, max(0, count - window_parts))
            if not size:
                return False
            path = os.path.join(self.folder, name)
            os.replace(temporary, path)
            self._make_room(path)
            logger.info("Kept the fixed beginning of a prompt on disk: %d tokens, %.0f MB", count * part, size / 1e6)
            return True
        finally:
            _delete(temporary)

    def _may_take(self, size: int) -> bool:
        return size <= self.limit() and shutil.disk_usage(self.folder).free - size >= LEAVE_FREE

    def _names(self, owner: str, compiled: bool, token_ids: List[int], part: int) -> Iterator[Tuple[int, str]]:
        sha = _digest(json.dumps([FORMAT, self.identity, owner, compiled, part]), [])
        for count in range(1, len(token_ids) // part + 1):
            sha.update(_bytes(token_ids[(count - 1) * part:count * part]))
            yield count, sha.hexdigest() + ".kv"

    def _make_room(self, but: str) -> None:
        # All models together: the folders lie beside each other.
        files = sorted((one for one in files_in(os.path.dirname(self.folder), deep=True) if _is_ours(one[0]) and one[0] != but),
                       key=lambda one: one[2])
        total = os.path.getsize(but) + sum(size for _, size, _ in files)
        for path, size, _ in files:
            if total <= self.limit():
                break
            _delete(path)
            total -= size


def files_in(folder: str, deep: bool = False) -> List[Tuple[str, int, float]]:
    """ (path, bytes, when it was last used) of the files in `folder`; `deep`: in its folders. """
    found = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return found
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                found += files_in(entry.path) if deep else []
            elif entry.is_file(follow_symlinks=False):
                stat = entry.stat(follow_symlinks=False)
                found.append((entry.path, stat.st_size, stat.st_mtime))
        except OSError:
            continue
    return found


def delete_all(folder: str) -> int:
    """ Delete every kept beginning below `folder`. Returns the bytes that are free again. """
    freed = 0
    for path, size, _ in files_in(folder, deep=True):
        if _is_ours(path):
            freed += size if _delete(path) else 0
    return freed


def _is_ours(path: str) -> bool:
    name = os.path.basename(path)
    return name.endswith(".kv") or name.startswith("writing-")


def _bytes(token_ids) -> bytes:
    return struct.pack(f"<{len(token_ids)}q", *token_ids)


def _digest(head: str, token_ids):
    head = head.encode("utf-8", "surrogatepass")
    sha = hashlib.sha256(struct.pack("<q", len(head)) + head)
    sha.update(_bytes(token_ids))
    return sha


def _delete(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except OSError:
        return False


def _shapes(piece: Part) -> list:
    return [None if of is None else [[str(one.dtype).removeprefix("torch."), list(one.shape)] for one in of] for of in piece]


def _write(file, count: int, piece: Callable[[int], Optional[Part]], may_take: Callable[[int], bool], sliding, whole_from: int) -> int:
    shapes, sha, size = None, hashlib.sha256(), 0
    for index in range(count):
        part = piece(index)
        if part is None or shapes is not None and _shapes(part) != shapes:
            return 0
        if shapes is None:
            shapes = _shapes(part)
            if any(kind not in SIZES for of in shapes for kind, _ in of or ()):
                return 0
            short = [index for index in sliding if index < len(shapes) and shapes[index] is not None] if whole_from else []
            bytes_of = [0 if of is None else sum(one.numel() * one.element_size() for one in of) for of in part]
            head = json.dumps({"parts": count, "layers": shapes, "sliding": short, "whole_from": whole_from}).encode()
            head = MAGIC + struct.pack("<II", FORMAT, len(head)) + head
            size = len(head) + sha.digest_size + count * sum(bytes_of) - whole_from * sum(bytes_of[index] for index in short)
            if not may_take(size):
                return 0
            sha.update(head)
            file.write(head)
        for layer, of in enumerate(part):
            for one in () if of is None or index < whole_from and layer in short else of:
                raw = one.numpy().tobytes()
                sha.update(raw)
                file.write(raw)
    file.write(sha.digest())
    return size if count else 0


def _read(file, size: int) -> List[Tuple[Part, bool]]:
    import torch

    start = file.read(len(MAGIC) + 8)
    if start[:len(MAGIC)] != MAGIC:
        raise ValueError("not a file of this kind")
    version, length = struct.unpack("<II", start[len(MAGIC):])
    if version != FORMAT or length > size:
        raise ValueError("another format")
    raw = file.read(length)
    sha = hashlib.sha256(start + raw)
    head = json.loads(raw)
    each = [None if of is None else [(getattr(torch, kind), tuple(shape), SIZES[kind] * math.prod(shape)) for kind, shape in of]
            for of in head["layers"]]
    short, whole_from = set(head["sliding"]), head["whole_from"]
    of_part = sum(count for of in each for _, _, count in of or ())
    missing = whole_from * sum(count for index in short for _, _, count in each[index])
    if not 0 <= whole_from <= head["parts"] or len(start) + length + head["parts"] * of_part - missing + sha.digest_size != size:
        raise ValueError("its length is wrong")
    found = []
    for index in range(head["parts"]):
        part = []
        for layer, of in enumerate(each):
            if index < whole_from and layer in short:
                part.append(tuple(torch.zeros((1,) * len(shape), dtype=kind).expand(shape) for kind, shape, _ in of))
                continue
            tensors = []
            for kind, shape, count in of or ():
                data = bytearray(count)
                if file.readinto(data) != len(data):
                    raise ValueError("it ends too early")
                sha.update(data)
                tensors.append(torch.frombuffer(data, dtype=kind).reshape(shape))
            part.append(None if of is None else tuple(tensors))
        found.append((part, index < whole_from and bool(short)))
    if file.read(sha.digest_size) != sha.digest():
        raise ValueError("its contents have changed")
    return found
