"""
The in-app entry point (SPEC S3.1, #42; S3.2, #190).

The client's `InAppEngine` calls these two functions through Python Multiplatform when it runs
Gemstone's engine inside the app instead of talking to a server. They use the same registry, model
classes and leases as the server, and they never touch the network:

- `models()` lists the models stored on the device: the local store's models (under their catalogue
  name when they have one) and the derived models of them. A catalogue name whose weights are not on
  the device is left out, because using it would need a download.
- `chat(model_id, history, message)` yields the frames the WebSocket stream sends (S1.4): text,
  `<think>`, `</think>`, `<tool_call>...</tool_call>`, then `<EOS>`. The lease is released however the
  stream ends, including when the app stops reading and closes the generator. A model that is not on
  the device raises `LookupError`.
- `prepare(model_id)` loads a model before its first message, and `release_memory()` unloads what is idle.
- `pull(model_id)` downloads a model into the configured store with the same `HFStore.download` that
  `POST /api/pull` uses. It is the one call here that uses the network.
- `configure(...)` sets the app's own model directory, residency limits, thread count, device and
  weight format; until it is called, the server's registry and environment apply.
"""
import logging
import os
import threading
from typing import Dict, Iterator, List, Optional, Union

from . import registry as registry_module
from .harness import ChatHistory, Harness, time_prefix
from .registry import CATALOGUE, DEFAULT_KEEP_ALIVE, AliasStore, AssistantEntry, HFStore, Registry, assistant_options, graphs_dir, model_class_for, parse_bytes


EOS = "<EOS>"

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_configured: Optional[Registry] = None
_talk: dict = {}  # the conversation the app is in: its session's `id`, `model` and the history's `opening`


def configure(models_dir: Optional[str] = None, *, max_memory: Union[int, str, None] = None,
              max_loaded: int = 1, threads: Optional[int] = None, device: Optional[str] = None,
              quantization: Union[str, Dict[str, Optional[str]], None] = None, speculation: Optional[str] = None, engine_class=None) -> Registry:
    """
    The registry `models()` and `chat()` use from now on (SPEC S3.1). `models_dir` is laid out like
    `HF_HOME` (repositories in `hub/`, derived models in `gemstone/aliases.json`); None keeps the
    default Hugging Face cache. `max_memory` is bytes or a size such as "3GB" (0 = no budget).
    `threads` sets torch's intra-op thread count. `device` and `quantization` are the engine options;
    a model class's own options win. `quantization` is the format of every model, or `{Hugging Face id: format}`
    for the models that need one, where None is the weights as they are; the others load as `_app_format` says. `speculation` is off (default), on or auto (SPEC S1.18). A malformed value raises ValueError naming the setting, and the
    earlier configuration stays. The earlier registry's models are unloaded. `engine_class` replaces
    `engine.Engine` (tests).
    """
    from .settings import parse_device, parse_speculation
    speculation = parse_speculation(speculation, "speculation")
    device = parse_device(device, "device")
    try:
        memory = 0 if max_memory is None else max(0, parse_bytes(max_memory))
    except ValueError as e:
        raise ValueError(f"max_memory={max_memory!r} is not a size: use bytes or a number with a unit, e.g. 3GB.") from e
    if not isinstance(max_loaded, int) or max_loaded < 1:
        raise ValueError(f"max_loaded={max_loaded!r}: at least one model must be loadable.")
    if threads is not None and (not isinstance(threads, int) or threads < 1):
        raise ValueError(f"threads={threads!r}: use a positive thread count, or None for torch's default.")

    hub = os.path.join(models_dir, "hub") if models_dir is not None else None
    aliases = AliasStore(os.path.join(models_dir, "gemstone", "aliases.json")) if models_dir is not None else None

    store = HFStore(hub)

    def load(hf_id: str):
        engine = engine_class
        if engine is None:
            from .engine import Engine as engine
        cls = model_class_for(hf_id)
        formats = quantization if isinstance(quantization, dict) else {hf_id: quantization} if quantization else {}
        weight_format = formats[hf_id] if hf_id in formats else _app_format(hf_id, device)
        options = {"device": device, **({"quantization": weight_format} if weight_format else {})}
        return engine(hf_id, context_length=cls.context_length or None, local_files_only=True,
                      cache_dir=hub, graphs_dir=graphs_dir(models_dir),
                      **{**assistant_options(hf_id, store, speculation), **options, **cls.engine_options})

    if threads is not None:
        _use_threads(threads)
    new = Registry(loader=load, store=store, max_loaded=max_loaded, max_memory=memory, aliases=aliases,
                   speculation=speculation)
    global _configured
    with _lock:
        old, _configured = _configured, new
    if old is not None:
        old.unload()
    return new


def _app_format(hf_id: str, device: Optional[str]) -> Optional[str]:
    """ The format a catalogue model takes in the app unless the app names one: None is the weights as they are. """
    wanted = next((entry.app_format for entry in CATALOGUE.values() if entry.hf_id == hf_id), None)
    if wanted is None or (device or "cpu") != "cpu":
        return None
    try:
        from torchnative.quant import TorchnativeConfig  # noqa: F401  another torch has no such format
    except ImportError:
        return None
    return wanted


def _use_threads(threads: int) -> None:
    """
    torchnative (0.1.0b12) has no `set_num_threads`: its thread pools take their size from the environment
    when they are first used, so there this has to come before the first computation.
    """
    os.environ["RAYON_NUM_THREADS"] = os.environ["CANDLE_NUM_THREADS"] = str(threads)
    import torch
    try:
        torch.set_num_threads(threads)
    except NotImplementedError:
        pass


def current() -> Registry:
    """ The registry `models()` and `chat()` use: the configured one, else the server's. """
    with _lock:
        return _configured if _configured is not None else registry_module.registry


def reset() -> None:
    """ Back to the server's registry, unloading the configured one's models (tests). """
    global _configured
    with _lock:
        old, _configured = _configured, None
        _talk.clear()
    if old is not None:
        old.unload()


def _registry(registry):
    return registry if registry is not None else current()


def models(registry=None) -> List[dict]:
    """
    The models stored on the device: `id`, `hf_id`, `model_name`, `model_description`, and for a model that
    others can draft for `assistants` and `speculation`, as `GET /api/models` gives them (SPEC S1.18).
    """
    reg = _registry(registry)
    listed = [m for m in reg.models() if reg.store.get(m["hf_id"]) is not None]
    for m in listed:
        assistants = reg.assistants(m["hf_id"])
        if assistants:
            m.update(assistants=assistants, speculation=reg.speculation)
    return listed


def prepare(model_id: str, registry=None) -> bool:
    """
    Load `model_id` ahead of its first message, so that the load and the reading of its kept graphs (SPEC S1.11)
    do not fall into the first reply. False where it was not done (`Registry.prepare`): the first message loads it
    then. It stays as long as after a message. Never downloads.
    """
    reg = _registry(registry)
    return reg.prepare(reg.resolve(model_id))


def release_memory(registry=None) -> bool:
    """
    Unload the models unless one is answering: the device runs short of memory, or the app is not in use. One that
    answers lets go of the prompts it kept (S1.12).
    """
    reg = _registry(registry)
    reg.forget_prompts()
    return reg.unload_idle()


def offers(registry=None) -> List[dict]:
    """ The models the app proposes for a download, as `GET /api/offers` gives them (SPEC S2.5), drafters included. """
    reg = _registry(registry)
    found = reg.offers()
    for offer in found:
        drafter = _drafter_of(reg, offer["hf_id"])
        offer["download_size"] += drafter.download_size if drafter is not None else 0
    return found


def _drafter_of(reg: Registry, hf_id: str) -> Optional[AssistantEntry]:
    """ The drafter that belongs to a download of `hf_id`: on a phone, where one was measured to help (SPEC S1.18). """
    if reg.speculation == "off" or not registry_module.on_phone():
        return None
    return next(iter(registry_module.assistants_of(hf_id)), None)


def pull(model_id: str, registry=None) -> str:
    """
    Download `model_id` (a Hugging Face id or a catalogue name) into the registry's store, the
    configured `models_dir` (SPEC S3.1). Returns the Hugging Face id. An unknown repository raises
    `LookupError`; weights Gemstone cannot load raise `UnsupportedModel`. On a phone the model's drafter comes with it.
    """
    for _ in pull_steps(model_id, registry):
        pass
    return _registry(registry).resolve(model_id)


def pull_plan(model_id: str, registry=None) -> dict:
    """
    What `pull` would download, before it starts: `model` (the Hugging Face id), `size`, `download_size` (what is
    not here yet) and `free_space` in bytes, and `downloaded`. Uses the network.
    """
    reg = _registry(registry)
    hf_id = reg.resolve(model_id)
    plan, drafter = reg.store.pull_plan(hf_id), _drafter_of(reg, hf_id)
    if drafter is not None and not plan["downloaded"]:
        there = reg.store.get(drafter.hf_id) is not None
        plan.update(size=plan["size"] + drafter.download_size,
                    download_size=plan["download_size"] + (0 if there else drafter.download_size))
    return plan


def pull_steps(model_id: str, registry=None) -> Iterator[dict]:
    """
    `pull`, yielding the progress events of `POST /api/pull`. Closing the iterator stops the download. The files of a
    drafter that comes with the model have its name before theirs. The model does not need it: without it, it is pulled.
    """
    reg = _registry(registry)
    hf_id = reg.resolve(model_id)
    yield from reg.store.download_iter(hf_id)
    drafter = _drafter_of(reg, hf_id)
    if drafter is not None and reg.store.get(drafter.hf_id) is None:
        try:
            for event in reg.store.download_iter(drafter.hf_id):
                yield {**event, "digest": f"{drafter.hf_id}/{event['digest']}"}
        except Exception as e:
            logger.warning("%s was downloaded without its drafter %s: %s", hf_id, drafter.hf_id, e)
    reg.unload_targets_of(hf_id)


def delete(model_id: str, registry=None) -> None:
    """
    Remove `model_id` from the device, unloading it first, and the drafter that came with it if no other model here
    has it. `LookupError` if it is not there.
    """
    reg = _registry(registry)
    hf_id = reg.resolve(model_id)
    if not reg.delete(hf_id):
        raise LookupError(f"model '{model_id}' is not on this device")
    drafter = _drafter_of(reg, hf_id)
    if drafter is not None and not any(drafter in assistants and reg.store.get(target) is not None
                                       for target, assistants in registry_module.ASSISTANTS.items()):
        reg.delete(drafter.hf_id)


def _session_for(hf_id: str, history: List[dict], message: str):
    """
    The session (S1.3) of the conversation this message goes on with, or a new one in place of the last. It
    keeps what the server keeps for a WebSocket session: the time the system prompt names, the tool results
    and the KV cache, so that a reply reads only what is new and runs on the compiled model (S1.11).
    """
    from .settings import Session

    opening = history[0].get("content") if history else message
    with _lock:
        goes_on = bool(history) and _talk.get("model") == hf_id and _talk.get("opening") == opening
        last = _talk.get("id")
        session = Session(hf_id, last if goes_on else None)
        if last is not None and not goes_on and _talk.get("model") == hf_id:
            # What every conversation begins with, the system prompt and the tools, need not be read again.
            before = Session(hf_id, last)
            session.kv_cache, before.kv_cache = before.kv_cache, session.kv_cache
        _talk.update(id=session.session_id, model=hf_id, opening=opening)
    if last is not None and last != session.session_id:
        try:
            Session.close(last)
        except ValueError:  # it expired
            pass
    return session


def chat(model_id: str, history: List[dict], message: str, registry=None,
         cancel: Optional[threading.Event] = None) -> Iterator[str]:
    """
    The reply to `message` after `history` (`[{"role", "content"}]`), one protocol frame per item,
    ending with `<EOS>`. `cancel`, when set, stops generation early.
    """
    reg = _registry(registry)
    hf_id = reg.resolve(model_id)
    if reg.store.get(hf_id) is None:
        raise LookupError(f"model '{model_id}' is not on this device")
    lease = reg.acquire(hf_id, DEFAULT_KEEP_ALIVE, False)  # fetch=False: never download
    cancel = cancel if cancel is not None else threading.Event()
    tokens = None
    try:
        session = _session_for(hf_id, history, message)
        chat_history = ChatHistory(time_prefix=time_prefix(session.created))
        chat_history.extend(history)
        tokens = Harness(lease.model).chat(chat_history, message, cancel=cancel,
                                           tool_call_caches=session.tool_call_caches,
                                           tool_result_views=session.tool_result_views, session_kv=session.kv_cache)
        for token in tokens:
            if token:
                yield token
        yield EOS
    finally:
        cancel.set()
        try:
            if tokens is not None:
                tokens.close()
        finally:
            reg.release(lease)
