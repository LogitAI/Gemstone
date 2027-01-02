from datetime import datetime
from typing import Optional
from uuid import uuid4
import logging
import os
import re
import threading
import time

from .kv_cache import cache_length, can_rewind, cache_memory_bytes, rewind, shorten

logger = logging.getLogger("gemstone.session")

# Idle seconds after which a session expires (GEMSTONE_SESSION_TTL; 0 = never). Default: 24 hours.
DEFAULT_SESSION_TTL = 24 * 3600.0
# Total bytes across all sessions' DynamicCache instances before the oldest session's KV cache is dropped.
DEFAULT_MAX_SESSION_KV_MEMORY = 512 * 1000 * 1000
clock = time.monotonic  # replaced by a fake clock in tests


def configure_logging() -> None:
    """
    Set the level of the `gemstone` loggers from GEMSTONE_LOG_LEVEL (default INFO; DEBUG also logs
    prompts and answers) and make sure they reach the console in uvicorn's format.
    """
    name = os.environ.get("GEMSTONE_LOG_LEVEL", "INFO").strip().upper()
    level = logging.getLevelName(name)
    log = logging.getLogger("gemstone")
    log.setLevel(level if isinstance(level, int) else logging.INFO)
    if not any(getattr(h, "_gemstone", False) for h in log.handlers):
        handler = logging.StreamHandler()
        handler._gemstone = True
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
        log.addHandler(handler)
        log.propagate = False


_DEVICE = re.compile(r"cpu|mps|cuda(:\d+)?")


def parse_device(value: Optional[str], setting: str = "GEMSTONE_DEVICE") -> str:
    """ `value` as a device (`cpu` when empty); ValueError naming `setting` and the accepted devices. """
    value = (value or "").strip().lower()
    if not value:
        return "cpu"
    if not _DEVICE.fullmatch(value):
        raise ValueError(f"{setting}={value!r} is not a device: use cpu, cuda, cuda:<index> or mps.")
    return value


def serving_device() -> str:
    """
    The device every engine the server loads runs on (GEMSTONE_DEVICE, SPEC S1.17): `cpu` (default),
    `cuda`, `cuda:<index>` or `mps`. A malformed value raises ValueError naming the accepted ones.
    """
    return parse_device(os.environ.get("GEMSTONE_DEVICE"))


def serving_quantization() -> Optional[str]:
    """ The weight format every engine loads with (GEMSTONE_QUANTIZATION, SPEC S1.16), or None. """
    value = os.environ.get("GEMSTONE_QUANTIZATION", "").strip().lower()
    return value or None


def speculation() -> str:
    """ Whether models draft with their assistant model (GEMSTONE_SPECULATION, SPEC S1.18): off (default), on or auto. """
    return parse_speculation(os.environ.get("GEMSTONE_SPECULATION"))


def parse_speculation(value: Optional[str], setting: str = "GEMSTONE_SPECULATION") -> str:
    value = (value or "").strip().lower() or "off"
    if value not in ("off", "on", "auto"):
        raise ValueError(f"{setting}={value!r} is not a mode: use off, on or auto.")
    return value


def engine_options(class_options: dict) -> dict:
    """ The server settings as Engine keyword arguments, under a model class's own options (which win). """
    options = {"device": serving_device()}
    quantization = serving_quantization()
    if quantization is not None:
        options["quantization"] = quantization
    return {**options, **class_options}


def session_ttl() -> float:
    try:
        return max(0.0, float(os.environ.get("GEMSTONE_SESSION_TTL", DEFAULT_SESSION_TTL)))
    except ValueError:
        return DEFAULT_SESSION_TTL


def _memory_setting(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    from .registry import parse_bytes
    try:
        return max(0, parse_bytes(value))
    except ValueError:
        return default


def max_session_kv_memory() -> int:
    return _memory_setting("GEMSTONE_MAX_SESSION_KV_MEMORY", DEFAULT_MAX_SESSION_KV_MEMORY)


def prefix_kv_memory() -> int:
    """
    The most one engine keeps of prompts it has read, for the next request that begins the same (S1.12): an eighth of
    the machine's memory, at most 2 GB, and on a phone at most 256 MB. 0 keeps nothing, and so does the older
    GEMSTONE_PREFIX_CACHES=0; their number has no other limit than the memory.
    """
    from .registry import device_memory, on_phone
    if os.environ.get("GEMSTONE_PREFIX_CACHES", "").strip() == "0":
        return 0
    most = 256_000_000 if on_phone() else 2_000_000_000
    return _memory_setting("GEMSTONE_PREFIX_KV_MEMORY", min(most, (device_memory() or 8_000_000_000) // 8))


def prompt_disk() -> int:
    """
    The most bytes of fixed beginnings of prompts on disk (GEMSTONE_PROMPT_DISK, SPEC S1.12; 0 keeps none). Default 1 GB for a
    server that only this computer can reach, and nothing for one open to the network or on a phone (owner, 2027-01-02).
    What was turned off in the app stays off.
    """
    from .registry import on_phone
    from .security import reached_from_here_only
    if os.path.exists(_prompts_off()):
        return 0
    return _memory_setting("GEMSTONE_PROMPT_DISK", 1_000_000_000 if reached_from_here_only() and not on_phone() else 0)


def _prompts_off() -> str:
    from .registry import prompts_dir
    return os.path.join(prompts_dir(), "off")  # an empty file: the switch in the app is off


def prompt_disk_state() -> dict:
    """ For the app: whether the beginnings of prompts are kept on disk, whether its switch can turn that on, and their size. """
    from .prompt_disk import files_in
    from .registry import prompts_dir
    off = os.path.exists(_prompts_off())
    on = prompt_disk() > 0
    size = sum(size for path, size, _ in files_in(prompts_dir(), deep=True) if path != _prompts_off())
    return {"on": on, "available": on or off, "bytes": size}


def keep_prompts(on: bool) -> None:
    """ The switch in the app. Off deletes what is there. """
    from .prompt_disk import delete_all
    from .registry import prompts_dir
    if on:
        try:
            os.unlink(_prompts_off())
        except FileNotFoundError:
            pass
        return
    os.makedirs(prompts_dir(), mode=0o700, exist_ok=True)
    with open(_prompts_off(), "w"):
        pass
    delete_all(prompts_dir())


class SessionKVCache:
    """
    One session's KV cache (`past_key_values`, growing or preallocated) and the token sequence it covers (SPEC S1.4, #211).
    On the next turn, `prepare` crops the cache back to the longest common prefix with the new prompt
    tokens (leaving at least one suffix token to prefill).
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.hf_id: Optional[str] = None
        self.token_ids: list[int] = []
        self.past_key_values = None
        self.memory_bytes: int = 0

    def seq_length(self) -> int:
        if self.past_key_values is None:
            return 0
        return cache_length(self.past_key_values)

    @property
    def room(self) -> Optional[int]:
        """ How many tokens fit `GEMSTONE_MAX_SESSION_KV_MEMORY`, or None before the first reply or without a limit. """
        budget, held = max_session_kv_memory(), self.seq_length()
        if budget <= 0 or not held or not self.memory_bytes:
            return None
        return budget * held // self.memory_bytes

    def clear(self) -> None:
        self.hf_id = None
        self.token_ids = []
        self.past_key_values = None
        self.memory_bytes = 0

    def store(self, hf_id: str, token_ids: list[int], past_key_values) -> None:
        seq_len = cache_length(past_key_values)
        if past_key_values is None or seq_len <= 0:
            self.clear()
            return
        self.hf_id = hf_id
        self.token_ids = list(token_ids[:seq_len])
        self.past_key_values = past_key_values
        self.memory_bytes = cache_memory_bytes(past_key_values)

    def prepare(self, hf_id: str, prompt_ids: list[int]):
        if self.past_key_values is None or self.hf_id != hf_id or not prompt_ids:
            self.clear()
            return None
        seq_len = min(self.seq_length(), len(self.token_ids))
        max_common = min(seq_len, len(prompt_ids) - 1)
        common = 0
        while common < max_common and self.token_ids[common] == prompt_ids[common]:
            common += 1
        if common <= 0:
            self.clear()
            return None
        if not can_rewind(self.past_key_values, common):
            self.clear()  # the whole prompt is read again
            return None
        if self.seq_length() > common:
            rewind(self.past_key_values, common)
            self.token_ids = self.token_ids[:common]
            self.memory_bytes = cache_memory_bytes(self.past_key_values)
        return self.past_key_values

    def shorten_to(self, budget: int) -> None:
        """
        Keep the first tokens only, as many as `budget` bytes hold: the next prompt begins with them, and the
        system prompt and the tools come first. A cache that cannot be cut (`can_rewind`) stays whole.
        """
        held = self.seq_length()
        if self.memory_bytes <= budget or held <= 1:
            return
        length = max(1, held * budget // self.memory_bytes)
        if not can_rewind(self.past_key_values, length):
            return
        shorten(self.past_key_values, length)
        self.token_ids = self.token_ids[:length]
        self.memory_bytes = cache_memory_bytes(self.past_key_values)


# The model catalogue lives in the registry (registry.CATALOGUE, SPEC S1.2).

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
WEBPACK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webpack")


class Session:
    """
    Session Manager. A session holds a model name and its tool-result cache, never an engine:
    the registry (registry.py, SPEC S1.14) loads, shares and unloads models.
    """
    __sessions: dict[str, 'Session'] = {}
    # Routes run on worker threads and the WebSocket on the event loop: the map changes only under
    # this lock, so it holds without the GIL too (#180)
    __lock = threading.Lock()
    _initialized = False

    def __new__(cls, model_id: str = None, session_id: str = None):
        """ Create a new session or return an existing one """
        cls.sweep()
        with cls.__lock:
            session = cls.__sessions.get(session_id) if session_id else None
            if session is not None:
                session.last_used = clock()
                return session
        return super().__new__(cls)

    def __init__(self, model_id: str = None, session_id: str = None):
        """ Create a new session for the specified model """
        if not self._initialized:
            self._initialized = True

            if model_id is None:
                raise ValueError("Model ID must be specified")
            self.model_id = model_id
            # The random suffix keeps sessions created in the same second apart (each has its own cache)
            self.session_id = f"{model_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid4().hex[:8]}"
            self.last_used = clock()
            self.created = datetime.now()  # the time the conversation is told (S1.4)
            self.tool_call_caches: dict[str, str] = {}  # tool call id -> result (S1.6)
            self.tool_result_views: dict[str, str] = {}  # tool call id -> what later prompts show of it (S1.6)
            self.kv_cache = SessionKVCache()  # per-session DynamicCache (S1.4, #211)
            with self.__lock:
                self.__sessions[self.session_id] = self
                count = len(self.__sessions)
            logger.info("Session %s is CREATED for model %s (%d open)", self.session_id, model_id, count)

    @classmethod
    def sweep(cls) -> None:
        """ Drop the sessions idle longer than the TTL, with their tool and KV caches. """
        ttl = session_ttl()
        if ttl <= 0:
            return
        now = clock()
        with cls.__lock:
            expired = [(sid, cls.__sessions.pop(sid)) for sid, s in list(cls.__sessions.items()) if now - s.last_used > ttl]
        for sid, session in expired:
            logger.info("Session %s EXPIRED after %.0f s idle", sid, ttl)
            session.tool_call_caches.clear()
            session.tool_result_views.clear()
            kv = getattr(session, "kv_cache", None)
            if kv is not None:
                kv.clear()

    @classmethod
    def close(cls, session_id: str):
        """ Close the session. The model stays resident for its keep_alive (S1.14). """
        with cls.__lock:
            session = cls.__sessions.pop(session_id, None)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        session.tool_call_caches.clear()
        session.tool_result_views.clear()
        kv = getattr(session, "kv_cache", None)
        if kv is not None:
            kv.clear()
        logger.info("Session %s is DELETED for model %s", session_id, session.model_id)

    @classmethod
    def clear_model_caches(cls, hf_id: Optional[str] = None) -> None:
        """ Free the KV caches of sessions using `hf_id` (or every model when None) on unload/eviction (S1.14). """
        with cls.__lock:
            sessions = list(cls.__sessions.values())
        for session in sessions:
            kv = getattr(session, "kv_cache", None)
            if kv is not None and (hf_id is None or kv.hf_id == hf_id):
                kv.clear()

    @classmethod
    def enforce_kv_budget(cls, current: Optional[SessionKVCache] = None) -> None:
        """
        Drop the oldest sessions' KV caches until total session KV memory fits `GEMSTONE_MAX_SESSION_KV_MEMORY`.
        `current`, the one just used, is never dropped: if it is too large alone, it keeps its beginning.
        """
        budget = max_session_kv_memory()
        if budget <= 0:
            return
        with cls.__lock:
            sessions = sorted(
                (s for s in cls.__sessions.values() if getattr(getattr(s, "kv_cache", None), "memory_bytes", 0) > 0),
                key=lambda s: s.last_used,
            )
        others = [s.kv_cache for s in sessions if s.kv_cache is not current]
        total = sum(kv.memory_bytes for kv in others) + (current.memory_bytes if current is not None else 0)
        while total > budget and others:
            oldest = others.pop(0)
            total -= oldest.memory_bytes
            oldest.clear()
        if current is not None and total > budget:
            current.shorten_to(budget)
