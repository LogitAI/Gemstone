"""
The serving engine (SPEC S1.11): one transformers-based engine for every model.

It uses only the public `torch` / `transformers` API, so it runs on whatever `import torch`
resolves to: upstream PyTorch, or torchnative, which replaces `import torch` on device.

Concurrent requests are served by continuous batching (S1.12) on a paged KV cache (S1.13):
transformers' `ContinuousBatchingManager` with `sdpa` (default; formerly `paged|sdpa`) or `paged|eager`
attention, both plain torch ops. Sampling is done per request by Gemstone's own logits
processors (`_SAMPLERS` below), so temperature / top-k / top-p / min-p / seed are per request and a
seeded sample does not depend on which other requests share the batch.

Requests the batch cannot serve take the exclusive path, which is the M1 engine unchanged: one
`model.generate` at a time, with no batched request running. See `Engine.__call__`.
"""
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, Generator, List, Optional, Tuple, Union
import copy
import hashlib
import inspect
import itertools
import json
import logging
import os
import queue
import random
import threading
import time

from .batch_attention import attend_to_own_keys, forget
from .kv_cache import cache_argument, cache_memory_bytes, empty_static, growing_cache, reads_first_token_alone, static_cache, stays_whole, takes_static_cache
from .prefix_cache import PART, SPARE, PrefixCaches, new_cache, parts
from .prompt_disk import Beginnings, PromptDisk
from .reply_marks import ReplyMarks
from .models.gemma4_assistant import MODEL_TYPES as GEMMA4_ASSISTANTS, TARGET_MODEL_TYPES, is_gemma4_assistant, only_accepted_kv, repair_kv_sharing, text_only


logger = logging.getLogger("gemstone.engine")  # under `gemstone`, which configure_logging prints (#282)

DEFAULT_QUEUE_TIMEOUT = 300  # seconds a request may wait for the model before it is refused as busy


class ModelBusy(TimeoutError):
    """
    A request waited `queue_timeout` for the model (or a load waited `load_timeout` for room, see
    the registry) and it stayed busy: the APIs answer 503 and the WebSocket closes with 1013.
    """


class PromptTooLong(ValueError):
    """ The prompt leaves no room for an answer in the model's context. Raised before anything is generated. """

    def __init__(self, prompt_tokens: int, context_length: int):
        super().__init__(f"The prompt ({prompt_tokens} tokens) exceeds the context length ({context_length} tokens).")
        self.prompt_tokens, self.context_length = prompt_tokens, context_length


def queue_timeout_default() -> float:
    """ `GEMSTONE_QUEUE_TIMEOUT` (seconds or a duration such as "5m"; 0 or negative: wait without a limit), else 5 minutes. """
    value = os.environ.get("GEMSTONE_QUEUE_TIMEOUT")
    if value is None or not value.strip():
        return DEFAULT_QUEUE_TIMEOUT
    from .registry import parse_keep_alive  # the same duration syntax as the other timeouts
    try:
        return parse_keep_alive(value)
    except ValueError as e:
        raise ValueError(f"GEMSTONE_QUEUE_TIMEOUT: {e}") from e

# Attention implementations of the batched path. Both are plain torch ops (gather + SDPA, or
# gather + matmul/softmax), so they are the ones torchnative can run. From transformers 5.19 the
# manager runs SDPA paged under the plain `sdpa` name; `paged|sdpa` is deprecated (a FutureWarning
# in 5.23, removed after it). `paged|eager` keeps its prefix.
PAGED_ATTENTION = {
    "sdpa_paged": "sdpa",
    "eager_paged": "paged|eager",
}

# Logits-processor kwargs of a greedy request: neutral values for every sampler, and a negative
# seed, which makes the final draw keep the scores so the manager's argmax picks the top token.
_GREEDY = dict(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=-1)

# The value of each sampler argument at which its filter is an identity. A filter whose argument
# is neutral for every row it would process is skipped, on both paths (#74): on torchnative each
# one costs a sort, a softmax or a cumulative sum over the whole vocabulary per decode step.
# `api/tests/test_sampler_rng.py` checks each predicate against the filter it stands for.
_NEUTRAL = {
    "temperature": lambda value: value == 1.0,
    "top_k": lambda k: k <= 0,
    "top_p": lambda p: p >= 1.0,
    "min_p": lambda p: p <= 0.0,
    "seed": lambda seed: seed < 0,
}


class _LockedTokenizer:
    """
    Thread-safe proxy for a Hugging Face tokenizer.
    Acquires `lock` only around individual tokenizer method calls (`__call__`, `encode`, `decode`,
    `apply_chat_template`, `batch_decode`, `convert_tokens_to_ids`, `convert_ids_to_tokens`),
    and delegates attribute reads directly to the underlying tokenizer via `__getattr__`.
    """
    def __init__(self, tokenizer: Any, lock: threading.Lock):
        object.__setattr__(self, "_tokenizer", tokenizer)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "marks", ReplyMarks(tokenizer))

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer(*args, **kwargs)

    def encode(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer.encode(*args, **kwargs)

    def decode(self, tokens, *args, skip_special_tokens=False, **kwargs):
        with self._lock:
            if skip_special_tokens and self.marks.by_id:
                return self.marks.decode(self._tokenizer.decode, tokens)
            return self._tokenizer.decode(tokens, *args, skip_special_tokens=skip_special_tokens, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer.apply_chat_template(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer.batch_decode(*args, **kwargs)

    def convert_tokens_to_ids(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer.convert_tokens_to_ids(*args, **kwargs)

    def convert_ids_to_tokens(self, *args, **kwargs):
        with self._lock:
            return self._tokenizer.convert_ids_to_tokens(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class Engine:
    """
    Loads one causal LM and streams chat completions from it.

    Concurrent callers are batched together (continuous batching); see `__call__` for the
    requests that instead run alone. A generation stops when its `cancel` event is set or its
    stream is closed (#35); in a batch only that request is removed.
    """

    alone_first = True  # a request that finds the model free runs alone until another one comes (S1.12)
    speculation = "off"  # whether requests draft (SPEC S1.18); `__init__` sets it for an engine with a drafter
    _prefixes = PrefixCaches(0)  # keeps nothing; `__init__` gives every engine its own (S1.12)
    _on_gpu = False  # torchnative runs the model on a GPU (S1.11)
    _compiled = None  # the model compiled in the background for the exclusive path (torchnative only, S1.11)
    _graphs_were_kept = False  # whether an earlier start left graphs, which are read in seconds
    _compiled_drafts = False  # whether it was compiled for the drafter as well (S1.18)
    _compiled_assistant = None  # what it was compiled for: the drafter, with hooks of its own
    _position_bytes: Optional[int] = None  # the keys and values of one token, asked for at the first long prompt
    _in_parts: Optional[bool] = None  # whether long prompts are read in parts (S1.12); asked for at the first one

    def __init__(
        self,
        model_id: str,
        *,
        revision: Optional[str] = None,
        dtype=None,
        device: str = "cpu",
        quantization: Optional[str] = None,
        chat_template: Optional[str] = None,
        context_length: Optional[int] = None,
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        local_files_only: bool = False,
        batching: bool = True,
        attn_implementation: str = "sdpa_paged",
        kv_cache_tokens: int = 8192,
        page_size: int = 64,
        max_batch_tokens: int = 256,
        max_batch_requests: int = 16,
        queue_timeout: Optional[float] = None,
        assistant_model: Optional[str] = None,
        num_assistant_tokens: Optional[int] = None,
        speculation: str = "off",
        compiled: bool = True,
        graphs_dir: Optional[str] = None,
        prompts_dir: Optional[str] = None,
    ):
        """
        `batching=False` turns continuous batching off: every request takes the exclusive path.
        `attn_implementation` is `"sdpa_paged"` or `"eager_paged"`. `kv_cache_tokens` is the size of
        the paged KV cache shared by all batched requests, in tokens, allocated in pages of
        `page_size` tokens. `max_batch_tokens` caps the tokens of one forward pass (longer prompts are
        prefilled in chunks) and `max_batch_requests` the requests decoded together.
        `queue_timeout` (seconds, default `GEMSTONE_QUEUE_TIMEOUT` or 300; 0 or negative: no limit) is
        how long a request waits for the model, behind an exclusive generation or for one to finish,
        before it fails with `ModelBusy`.
        `assistant_model` is a smaller model with the same vocabulary, or a drafter made for this model: a
        DFlash one or Gemma 4's own. It proposes blocks of `num_assistant_tokens` tokens (default: 4, or what the
        drafter was made for) for the requests that ask for it (`draft=True`, SPEC S1.18).
        `speculation` decides for the requests that do not say: `"off"` never drafts, `"on"` drafts for a
        request that finds the model free, `"auto"` does so only as long as drafting is the faster way here.
        `compiled=False` keeps torchnative from compiling the model for the exclusive path in the background.
        `graphs_dir` is a folder that keeps the compiled graphs, so the next load of this model does not compile
        again; None keeps none. It must be the application's own: torchnative trusts what is in it.
        """
        if speculation not in SPECULATION:
            raise ValueError(f"speculation must be one of {', '.join(SPECULATION)}, got {speculation!r}.")
        phases = _PhaseTimer()
        from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedConfig

        check_device(device)
        phases.mark("import")
        hub_kwargs = dict(revision=revision, cache_dir=cache_dir, local_files_only=local_files_only)
        model_kwargs = dict(hub_kwargs, **NO_HUB_CODE)
        if dtype is not None:
            model_kwargs["dtype"] = dtype
        if quantization is not None:
            model_kwargs["quantization_config"] = _quantization_config(quantization)

        self.model_id = model_id
        raw_tokenizer = AutoTokenizer.from_pretrained(model_id, **hub_kwargs)
        phases.mark("tokenizer")
        self._tokenizer_lock = threading.Lock()
        self.tokenizer = _LockedTokenizer(raw_tokenizer, self._tokenizer_lock)
        repair_kv_sharing()
        config = PreTrainedConfig.get_config_dict(model_id, **hub_kwargs)[0]
        if _use_torchnative_quantizers() and dtype is None and str(device) == "cpu" and _is_gemma_qat(config):
            # Its weights stay packed as published. What the layers hand on is bfloat16 there, which
            # torchnative's packed layers would turn to float32 and back, and its compile refuses.
            import torch

            model_kwargs["dtype"] = torch.float32
        model_kwargs.update(text_only(config))
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        phases.mark("weights")
        self.model = model.to(device).eval()
        phases.mark(f"to {device}")
        self.device = device
        self._assistant_model = None
        if assistant_model is not None:
            self._assistant_model = _load_assistant_model(assistant_model, num_assistant_tokens, self.model, raw_tokenizer, hub_kwargs)
            phases.mark("drafter")
        if self._assistant_model is not None:
            self.speculation = speculation
        self._speeds = _DraftSpeeds()
        self.quantization = quantization
        self.chat_template = chat_template
        self.context_length = context_length or getattr(self.model.config.get_text_config(), "max_position_embeddings", None)
        self._gate = _Gate()
        from .settings import prefix_kv_memory, prompt_disk
        self._prefixes = PrefixCaches(prefix_kv_memory())
        self._beginnings = Beginnings()
        self._fixed: Dict[str, List[int]] = {}
        if prompts_dir is not None and self._prefixes.on and str(device) == "cpu":
            self._sliding, self._prefixes.window_parts = _sliding_layers(self.model)
            self._prefixes.disk = PromptDisk(prompts_dir, prompt_disk, _identity(model_id, self.model, quantization))
        self.queue_timeout = queue_timeout if queue_timeout is not None else queue_timeout_default()

        # Continuous batching, or the reason it is off.
        self._batcher: Optional[_Batcher] = None
        self.batching_unavailable: Optional[str] = None
        self._on_gpu = _torchnative_gpu(self.model)
        if not batching:
            self.batching_unavailable = "turned off (batching=False)"
        elif self._on_gpu:
            self.batching_unavailable = "torchnative answers one request at a time on the GPU"
        else:
            try:
                self._batcher = _Batcher(
                    self.model,
                    self.tokenizer,
                    self._gate,
                    attn_implementation=attn_implementation,
                    kv_cache_tokens=kv_cache_tokens,
                    page_size=page_size,
                    max_batch_tokens=max_batch_tokens,
                    max_batch_requests=max_batch_requests,
                )
            except _BatchingUnavailable as e:
                self.batching_unavailable = str(e)
                logger.warning("Continuous batching is off for %s: %s", model_id, e)

        phases.mark("batching")
        if compiled and str(device) == "cpu" or self._on_gpu:
            self._graphs_were_kept = graphs_dir is not None and os.path.isdir(graphs_dir) and bool(os.listdir(graphs_dir))
            if self._assistant_model is not None:
                self._compiled_assistant = _with_own_hooks(self._assistant_model)
            self._compiled, self._compiled_drafts = _compile_in_background(self.model, self._compiled_assistant, graphs_dir)
        if self._on_gpu:
            self._check_gpu()

        # The footprint the registry budgets for (SPEC S1.14): weights plus the paged KV cache.
        if self._batcher is not None:
            self._batcher.queue_timeout = self._wait()
        self.memory_bytes = memory_bytes(self.model, kv_cache_tokens if self._batcher is not None else 0)
        if self._assistant_model is not None:
            self.memory_bytes += memory_bytes(self._assistant_model)
        first = next(self.model.parameters(), None)
        logger.info("Loaded %s on device %s (%s, quantization %s, batching %s) %s", model_id,
                    first.device if first is not None else device, str(self.model.dtype).removeprefix("torch."),
                    quantization or "none", "on" if self._batcher is not None else "off", phases)

    def _check_gpu(self):
        """
        Two sampled tokens, so that a torchnative that cannot serve this model on the GPU is refused here and not at
        the first request. A drafter that it does not compile is left out.
        """
        why = "it cannot compile the model there" if self._compiled is None else None
        if why is None:
            if self._assistant_model is not None and not self._compiled_drafts:
                logger.warning("The drafter is off: torchnative does not compile it, which the GPU needs.")
                self._assistant_model = self._compiled_assistant = None
            try:
                for _ in self._generate_exclusive([0, 0], 2, 0.8, 0.95, 40, 0.0, 1.0, 1.0, 1, None, {}):
                    pass
            except NotImplementedError as e:
                why = str(e).splitlines()[0]
        if why is not None:
            self.close()
            raise ValueError(f"The installed torchnative does not run this model on {self.model.device.type!r} ({why}). "
                             "Use the device 'cpu', or a newer torchnative.")

    @property
    def batching(self) -> bool:
        """ Whether concurrent requests are batched (False: every request runs alone). """
        return self._batcher is not None

    def close(self):
        """
        Stop the batching loop and release its KV cache, and let go of the compiled model. The engine keeps
        serving on the exclusive path.
        """
        if self._compiled is not None:
            fast, self._compiled = self._compiled, None
            fast.torchnative_compile["background"].stop()
        self._prefixes.disk = None
        self._prefixes.clear()
        if self._batcher is not None:
            batcher, self._batcher = self._batcher, None
            batcher.close()

    def _reads_in_parts(self) -> bool:
        """ Whether the model's cache can be filled part by part: every layer keeps keys and values by position. """
        if self._in_parts is None:
            self._in_parts = takes_static_cache(self.model)
        return self._in_parts

    def _has_room_for_whole(self, length: int) -> bool:
        """ Whether keys and values for each of `length` tokens fit the budget of kept prompts and the free memory. """
        import torch
        from .registry import available_memory

        if self._position_bytes is None:  # one token through the model says it, for every architecture
            cache = new_cache(self.model)
            with torch.no_grad():
                self.model(input_ids=torch.ones((1, 1), dtype=torch.long, device=self.model.device), use_cache=True, **{cache_argument(): cache})
            self._position_bytes = cache_memory_bytes(cache)
        need, available = length * self._position_bytes, available_memory()
        return 0 < need <= self._prefixes.budget and (available is None or need + SPARE <= available)

    def _fixed_beginning(self, messages, tools, template: dict, input_ids: List[int]) -> int:
        """
        How many tokens of the prompt come before the talk: what it has in common with two others that have the same
        instructions and tools, and another first question. 0 without instructions and tools.
        """
        head = list(itertools.takewhile(lambda one: one.get("role") in ("system", "developer"), messages))
        if not head and not tools:
            return 0
        key = hashlib.sha256(json.dumps([head, tools, template], sort_keys=True, default=str).encode("utf-8", "surrogatepass")).hexdigest()
        fixed = self._fixed.get(key)
        if fixed is None:
            one, other = (self.tokenizer(self.tokenizer.apply_chat_template(
                [*head, {"role": "user", "content": question}], tools=tools or None, chat_template=self.chat_template,
                add_generation_prompt=True, tokenize=False, **template), add_special_tokens=False)["input_ids"] for question in ("a", "Zwei?"))
            fixed = self._fixed[key] = list(one[:_common(one, other)])
            while len(self._fixed) > 8:
                del self._fixed[next(iter(self._fixed))]
        return _common(fixed, input_ids)

    def _write_beginning(self, owner: str, token_ids: List[int], compiled: bool) -> None:
        """ Put the whole parts of `token_ids` on disk, part by part, and never beside a generation. """
        prefixes, disk = self._prefixes, self._prefixes.disk

        def piece(index):
            with self._gate.exclusive(None):
                return prefixes.piece(owner, token_ids, compiled, index) if prefixes.disk is disk and disk.on else None

        def write():
            try:
                disk.write(owner, compiled, token_ids, PART, piece, self._sliding, prefixes.window_parts)
            except Exception as e:  # a full disk, for one: the answers do not need the file
                logger.warning("The fixed beginning of a prompt could not be written: %s", e)

        if disk is not None and not disk.has(owner, compiled, token_ids, PART):
            threading.Thread(target=write, daemon=True, name="gemstone-prompt-disk").start()

    def _wait(self) -> Optional[float]:
        """ The longest a request waits for the model (None: without a limit). """
        timeout = getattr(self, "queue_timeout", None)
        return timeout if timeout and timeout > 0 else None

    def embed(self, texts: List[str], truncate: bool = True) -> List[List[float]]:
        """
        One embedding per text (Ollama's `/api/embed`, SPEC S1.15): the mean of the model's last
        hidden state over the text's tokens, scaled to unit length. A text longer than the context
        is cut to it, or with `truncate=False` refused (ValueError). Runs on the exclusive path, so
        it never overlaps a batched generation (which switches the model's attention).
        """
        import torch

        encoded = []
        for text in texts:
            ids = list(self.tokenizer(text, add_special_tokens=True)["input_ids"])
            if not ids:
                raise ValueError("cannot embed an empty input")
            if self.context_length and len(ids) > self.context_length:
                if not truncate:
                    raise ValueError(f"the input ({len(ids)} tokens) exceeds the context length ({self.context_length})")
                ids = ids[:self.context_length]
            encoded.append(ids)

        base = getattr(self.model, "base_model", None) or self.model  # the decoder without the LM head
        vectors = []
        with self._gate.exclusive(self._wait()), torch.no_grad():
            for ids in encoded:
                inputs = torch.tensor([ids], dtype=torch.long, device=self.model.device)
                hidden = base(input_ids=inputs).last_hidden_state[0].float()
                vectors.append(torch.nn.functional.normalize(hidden.mean(dim=0), dim=0).tolist())
        return vectors

    def __call__(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        stream: bool = True,
        max_new_tokens: int = 512,
        repeat_penalty: float = 1.0,
        seed: Optional[int] = None,
        cancel: Optional[threading.Event] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        session_kv: Optional[Any] = None,
        draft: Optional[bool] = None,
        settled: Optional[Dict[str, Any]] = None,
        prefix_owner: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Stream the reply to `messages` as text chunks.

        `chat_template_kwargs` are extra variables for the chat template (`enable_thinking=False`
        switches Qwen3's reasoning off). Unlike `kwargs` they do not make the request exclusive.

        `stream` is accepted for compatibility with the model layer and ignored: the reply is
        always produced as a stream. `max_new_tokens <= 0` means "as many as fit": up to the context
        length, but when the request can join the batch, up to what the paged KV cache holds
        (`min(context length, kv_cache_tokens)` in total with the prompt), so a request that sets
        no limit still batches. A request that sets a larger limit explicitly takes the exclusive
        path. A limit larger than the room the prompt leaves in the context ends at that room; a prompt
        that leaves none raises `PromptTooLong`. `settled`, when given, gets the limit in force as
        `max_new_tokens`, so that a caller can tell an answer that was cut from one that ended.
        `prefix_owner`, for the exclusive path: the prompt may begin with what an earlier request of the same
        owner read, and is kept for the next one (`prefix_cache.py`). The answer is the same without it.
        A request that waits for the model longer than `queue_timeout` raises `ModelBusy`.

        The request joins the running batch unless it needs something the batch does not do, in
        which case it takes the exclusive path (`model.generate`, alone, as in M1):
        batching is off or unavailable (`batching_unavailable` says why); `typical_p != 1` or
        `repeat_penalty != 1`; extra keyword arguments (they go to `generate` unchanged); the
        prompt plus `max_new_tokens` does not fit in the paged KV cache; or `draft=True`, which
        lets the engine's drafter propose tokens, of which the model keeps its own picks (SPEC S1.18). `draft=None`
        leaves that to the engine's `speculation`. A drafting request that could have joined the batch goes
        on in it, where its last block ended, as soon as another request waits to join.
        """
        timed = pace = None
        plain = not kwargs
        if self.speculation != "off":
            visits, free = self._gate.look()
            self._speeds.are_of(self._compiled is not None and self._compiled.torchnative_compile["background"].ready)
            if draft is None:
                # Drafting runs alone, so a request that finds others at work joins the batch instead.
                draft = free and plain and (self.speculation == "on" or self._speeds.drafting_is_next())
                if draft and self.speculation == "auto":
                    pace = _Pace(self._speeds.plain() or 0.0)
            if self.speculation == "auto" and free and not draft:
                timed = self._speeds.timed
        if draft:
            if self._assistant_model is None:
                raise ValueError(f"{self.model_id} was loaded without a drafter (assistant_model).")
            kwargs["assistant_model"] = self._assistant_model
            if hasattr(self._assistant_model.config, "target_layer_ids"):
                kwargs["speculation_type"] = "dflash"
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            chat_template=self.chat_template,
            add_generation_prompt=True,
            tokenize=False,
            **(chat_template_kwargs or {}),
        )
        input_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_length = len(input_ids)
        batcher = self._batcher
        batchable = batcher is not None and session_kv is None and typical_p == 1.0 and repeat_penalty == 1.0 and plain
        room = None if self.context_length is None else self.context_length - prompt_length
        if room is not None and room <= 0:
            raise PromptTooLong(prompt_length, self.context_length)
        if max_new_tokens <= 0:
            if room is None:
                raise ValueError("max_new_tokens must be positive when the context length is unknown.")
            max_new_tokens = room
            if batchable:
                # No limit was set: take what the paged KV cache can hold, so the request batches.
                # A prompt that already fills the cache cannot, and runs exclusive up to the context.
                fitting = min(self.context_length, batcher.kv_cache_tokens) - prompt_length
                if fitting > 0:
                    max_new_tokens = fitting
        elif room is not None:
            max_new_tokens = min(max_new_tokens, room)
        if settled is not None:
            settled["max_new_tokens"] = max_new_tokens

        fixed = 0  # how much of the prompt may be written to disk
        disk = self._prefixes.disk
        if prefix_owner is not None and disk is not None and disk.on and prompt_length > PART and session_kv is None:
            length = self._fixed_beginning(messages, tools, chat_template_kwargs or {}, input_ids) // PART * PART
            question = next((one for one in messages if one.get("role") not in ("system", "developer")), None)
            if length and self._beginnings.twice(prefix_owner, input_ids[:length], json.dumps(question, sort_keys=True, default=str)):
                fixed = length
        params = None  # what the batch needs to serve the request
        if batchable and batcher.fits(prompt_length + max_new_tokens):
            if temperature > 0 and seed is None:
                seed = random.SystemRandom().randrange(2**62)
            if temperature > 0:
                params = dict(
                    temperature=float(temperature),
                    top_k=int(top_k or 0),
                    top_p=float(top_p if top_p is not None else 1.0),
                    min_p=float(min_p or 0.0),
                    seed=int(seed),
                )
            else:
                params = dict(_GREEDY)
        alone = (input_ids, max_new_tokens, temperature, top_p, top_k, min_p, typical_p, repeat_penalty, seed, cancel,
                 kwargs, session_kv, params, pace, prefix_owner, fixed)
        if params is not None and not draft:
            chunks = self._alone_or_batched(alone, batcher.stream(input_ids, max_new_tokens, params, cancel))
        else:
            chunks = self._generate_exclusive(*alone)
        if timed is not None:
            chunks = timed(chunks, self.tokenizer, lambda: self._gate.look()[0] == visits + 1)
        fast = self._compiled
        self._wait_for_kept_graphs(cancel)
        # The compile rests while a request runs, a batched one too: they would share the cores.
        with fast.torchnative_compile["background"].busy() if fast is not None else nullcontext():
            marks = getattr(self.tokenizer, "marks", None)
            if marks is not None and marks.thinks_already(input_ids):
                yield "<think>\n"
            yield from chunks

    def _wait_for_kept_graphs(self, cancel=None, most: float = 20.0) -> None:
        """
        Let the graphs of an earlier start be read before a reply. A reply that starts without them runs uncompiled
        to its end, at about half the speed on a phone. A compile takes minutes and is not waited for: neither the first
        one, nor the one that follows when the kept graphs do not hold.
        """
        if self._compiled is None or not self._graphs_were_kept:
            return
        compiled, until = self._compiled.torchnative_compile, time.monotonic() + most
        background = compiled["background"]
        while not background.wait(0.05):
            if cancel is not None and cancel.is_set():
                return
            if background.error is not None or compiled["engine"].stats["translate"] > 0 or time.monotonic() > until:
                break
        self._graphs_were_kept = False  # one wait for each load

    def _alone_or_batched(self, alone: tuple, batched) -> Generator[str, None, None]:
        """ A request that finds the model free runs alone, which is faster, until another one comes; else in the batch. """
        with self._gate.at_once() if self.alone_first else nullcontext() as share:
            if share is not None:
                yield from self._generate_exclusive(*alone, share=share)
                return
        yield from batched

    def _generate_exclusive(
        self, input_ids, max_new_tokens, temperature, top_p, top_k, min_p, typical_p, repeat_penalty, seed, cancel,
        kwargs, session_kv=None, batch_params=None, pace=None, prefix_owner=None, fixed=0, share=None,
    ) -> Generator[str, None, None]:
        """
        One `model.generate`, with no other generation running (the M1 engine). With `batch_params` it gives
        the model up at the next step's end when another request waits to join the batch, and goes on in it.
        With `pace` a drafting reply that turns out slower than one without the drafter goes on without it.
        A long prompt is read in parts, of which `prefix_owner` may have some from an earlier request, and between
        which it can be given up as well. `fixed`: so many of its tokens may be written to disk. `share`: the caller holds the gate already, and this is what it gave.
        """
        import torch
        from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        gate, batcher, stop = self._gate, self._batcher, threading.Event()
        prompt_length = len(input_ids)
        accepted: List[int] = []  # the reply's tokens at the hand-over
        given_up = threading.Event()  # there was a hand-over
        ends = ()  # the tokens that end a reply, asked for only where one may be given up and continued
        if pace is not None:
            eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            ends = eos if isinstance(eos, (list, tuple)) else () if eos is None else (eos,)

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **_):
                if stop.is_set() or (cancel is not None and cancel.is_set()):
                    return True
                if batch_params is None or not gate.batch_waits():
                    if pace is None:
                        return False
                    length = input_ids.shape[1]
                    complete = length - prompt_length >= max_new_tokens or int(input_ids[0, -1]) in ends
                    return not complete and pace.gives_up(length)
                tokens = input_ids[0, prompt_length:].tolist()
                if len(tokens) >= max_new_tokens or tokens[-1] in batcher.eos_tokens:
                    return False  # the reply is complete: `generate` ends it
                accepted.extend(tokens)
                given_up.set()
                return True

        kv_lock = getattr(session_kv, "lock", None) or nullcontext()
        with kv_lock, gate.exclusive(self._wait()) if share is None else nullcontext(share) as share:
            # On the GPU torchnative takes the ids on the CPU: our stop test and sampler then work there, as transformers lets them.
            inputs = torch.tensor([input_ids], dtype=torch.long, device="cpu" if self._on_gpu else self.model.device)
            if batch_params is None:
                streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            else:
                streamer = _TokenStreamer()
            # `generate` runs greedily and Gemstone's own sampler, the one the batch uses (S1.12),
            # picks the token from the request's seed: no torch RNG is touched (FT7, #182).
            generation_kwargs = dict(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repeat_penalty,
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([_Stop()]),
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            # The compiled model takes what it was compiled for: `generate` as this method calls it.
            # Until its graphs are there the own model is faster: uncompiled, every token would copy
            # the whole preallocated cache, which without a token limit has room for the full context.
            model, fast = self.model, self._compiled
            takes = not kwargs or self._compiled_drafts and set(kwargs) == {"assistant_model"}
            # But the own model's growing cache drops what leaves a sliding window, and then each question of a long
            # talk would read all of it again. The compiled one's keeps it, before its graphs are there as well.
            # On the GPU it is always the compiled one, which also serves without its graphs: only it takes ids on the CPU.
            if fast is not None and takes and (self._on_gpu or fast.torchnative_compile["background"].ready or (
                    session_kv is None and prefix_owner is not None and prompt_length > PART and self._prefixes.on
                    and self._reads_in_parts() and not stays_whole(model, prompt_length + max_new_tokens)
                    and self._has_room_for_whole(prompt_length))):
                model = fast
                if "assistant_model" in kwargs:
                    kwargs = {**kwargs, "assistant_model": self._compiled_assistant}
            past_kv = session_kv.prepare(self.model_id, input_ids) if session_kv is not None else None
            # Reading in parts costs a little, so only where a later request can go on from them, or where another one
            # may take the model over between two (what the batch serves keeps keys and values by position). What decides
            # it is the request and the settings, never an earlier one.
            in_parts = session_kv is None and pace is None and not kwargs and prompt_length > PART
            keeps = (in_parts and prefix_owner is not None and self._prefixes.on and self._reads_in_parts()
                     and (model is not self.model or stays_whole(model, prompt_length + max_new_tokens)))
            in_parts = in_parts and (keeps or batch_params is not None)
            held, compiled, taken = 0, model is not self.model, None
            if in_parts:
                if keeps:
                    past_kv, held = self._prefixes.take(
                        prefix_owner, input_ids, compiled,
                        lambda length: empty_static(model, prompt_length + max_new_tokens, length) if compiled else new_cache(model))
                    taken = past_kv
                if not compiled:
                    past_kv = generation_kwargs[cache_argument()] = past_kv if past_kv is not None else new_cache(model)
            if model is not self.model:
                generation_kwargs[cache_argument()] = static_cache(model, prompt_length + max_new_tokens, past_kv)
            if session_kv is not None:
                generation_kwargs["return_dict_in_generate"] = True
                generation_kwargs["use_cache"] = True
                if past_kv is not None and model is self.model:
                    past_kv = growing_cache(model, past_kv)
                    generation_kwargs[cache_argument()] = past_kv
            if temperature > 0:
                generation_kwargs.update(logits_processor=LogitsProcessorList([_ExclusiveSampler(
                    temperature=float(temperature),
                    top_k=int(top_k or 0),
                    top_p=float(top_p if top_p is not None else 1.0),
                    min_p=float(min_p or 0.0),
                    typical_p=float(typical_p if typical_p is not None else 1.0),
                    seed=int(seed) if seed is not None else random.SystemRandom().randrange(2**62),
                    prompt_length=len(input_ids),
                )]))
            generation_kwargs.update(kwargs)
            if pace is not None:
                generation_kwargs["return_dict_in_generate"] = True
                generation_kwargs["streamer"] = _PartStreamer(streamer, lambda: pace.gave_up)

            failure = []

            def run():
                try:
                    # torchnative's compiled model sees to both itself (torchnative#623).
                    drafting = "assistant_model" in generation_kwargs and model is self.model
                    with torch.no_grad(), \
                            _only_uncached_input(model) if drafting and cache_argument() in generation_kwargs else nullcontext(), \
                            _assistant_kv(model, generation_kwargs["assistant_model"]) if drafting else nullcontext():
                        cache = generation_kwargs.get(cache_argument())
                        if model is not self.model and prompt_length > 1 and reads_first_token_alone(model, cache):
                            model.generate(input_ids=inputs[:, :1], attention_mask=torch.ones_like(inputs[:, :1]),
                                           max_new_tokens=1, do_sample=False,
                                           pad_token_id=generation_kwargs["pad_token_id"], **{cache_argument(): cache})
                        read, result = held, None
                        for end in parts(held, prompt_length) if in_parts else ():
                            if stop.is_set() or (cancel is not None and cancel.is_set()):
                                break
                            if batch_params is not None and gate.batch_waits():
                                given_up.set()
                                break
                            model.generate(input_ids=inputs[:, :end], attention_mask=torch.ones_like(inputs[:, :end]),
                                           max_new_tokens=1, do_sample=False,
                                           pad_token_id=generation_kwargs["pad_token_id"], **{cache_argument(): cache})
                            read = end
                        else:
                            result = model.generate(**generation_kwargs)
                        if keeps:
                            self._prefixes.keep(prefix_owner, input_ids[:read], compiled, cache, taken)
                            if 0 < fixed <= read:
                                self._write_beginning(prefix_owner, input_ids[:fixed], compiled)
                        if result is None:  # cancelled or given up between two parts of the prompt
                            streamer.end()
                            return
                    if pace is not None and pace.gave_up:
                        rest = {k: v for k, v in generation_kwargs.items() if k not in ("assistant_model", "speculation_type")}
                        so_far = result.sequences
                        rest.update({
                            "input_ids": so_far, "attention_mask": torch.ones_like(so_far),
                            "max_new_tokens": prompt_length + max_new_tokens - so_far.shape[1],
                            "streamer": _PartStreamer(streamer, first=False), cache_argument(): getattr(result, cache_argument())})
                        with torch.no_grad():
                            result = model.generate(**rest)
                    if session_kv is not None:
                        sequences = getattr(result, "sequences", None)
                        past = getattr(result, cache_argument(), None)
                        if sequences is not None and past is not None:
                            session_kv.store(self.model_id, sequences[0].tolist(), past)
                            from .settings import Session
                            Session.enforce_kv_budget(session_kv)
                except BaseException as e:  # re-raised in the consumer
                    self._prefixes.drop(taken)
                    if session_kv is not None:
                        session_kv.clear()
                    failure.append(e)
                    streamer.end()

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            exhausted = False
            try:
                if batch_params is None:
                    for text in streamer:
                        if text:
                            yield text
                else:
                    # The batch's own rule turns tokens into text, so nothing is lost or said twice between the two.
                    reply, tokens = _ReplyText(self.tokenizer), []
                    for new in streamer:
                        tokens += new
                        yield from reply.more(tokens)
                    if not given_up.is_set():
                        yield from reply.more(tokens, done=True)
                exhausted = True
            finally:
                stop.set()  # the consumer stopped early, or the stream ended
                if not exhausted:
                    for _ in streamer:  # consume up to the end signal so nothing is left queued
                        pass
                worker.join()
            if pace is not None and pace.known:
                self._speeds.drafted(pace.gave_up)
            if failure:
                raise failure[0]
            if given_up.is_set():
                batcher.moving = turn = _Turn(len(input_ids) + len(accepted))
                share(batcher.start, batcher.stop)
                yield from batcher.run(
                    input_ids + accepted, max_new_tokens - len(accepted), batch_params, cancel, reply, accepted, turn)


def _common(one: List[int], other: List[int]) -> int:
    return next((at for at, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))


def _sliding_layers(model) -> tuple:
    """ The layers that look back over a window only, and in how many parts before a token that window can lie. """
    config = model.config.get_text_config()
    window, kinds = getattr(config, "sliding_window", None), getattr(config, "layer_types", None) or ()
    layers = tuple(index for index, kind in enumerate(kinds) if kind == "sliding_attention") if window else ()
    return layers, -(-(window - 1) // PART) if layers else 0


def _identity(model_id: str, model, quantization: Optional[str]) -> str:
    """ What keys and values depend on beside the tokens, for the names of `PromptDisk`'s files. """
    import platform
    import torch
    import transformers
    from .registry import weights_identity

    return json.dumps([weights_identity(model_id), str(model.dtype), str(model.device), quantization, torch.__version__,
                       transformers.__version__, platform.system(), platform.machine(), platform.python_version_tuple()[:2],
                       model.config.to_json_string()], sort_keys=True)


def _with_own_hooks(module):
    """
    `module` once more, on the same weights and submodules, whose hooks are its own. The compile in the background drafts
    while requests do, and torchnative (0.1.0b13) hooks the drafter for that. torch enters a hook before it notes that the
    hook takes `kwargs`, so a request in between got a `TypeError`.
    """
    twin = copy.copy(module)
    for name, value in vars(twin).items():
        if name.endswith(("_hooks", "_hooks_with_kwargs", "_hooks_always_called")) and isinstance(value, dict):
            vars(twin)[name] = type(value)()
    return twin


def _torchnative_gpu(model) -> bool:
    """ Whether torchnative runs `model` on Apple's GPU. PyTorch serves there as on the CPU, torchnative only what it compiles. """
    if model.device.type != "mps":
        return False
    try:
        import torchnative  # noqa: F401
    except ImportError:
        return False
    return True


def _compile_in_background(model, assistant_model=None, graphs_dir=None) -> tuple:
    """
    A model on the same weights that torchnative compiles in a thread, or None. It answers at once,
    uncompiled until the graphs are ready. PyTorch, and a torchnative without it, have none. The second
    value says whether it was compiled for the drafter too: for a DFlash one, and by a torchnative
    before #623, it is not, and drafting takes the uncompiled model. The graphs are kept in `graphs_dir`
    where torchnative can (torchnative#639).
    """
    try:
        from torchnative.compile import in_background
    except ImportError:
        return None, False
    if not takes_static_cache(model):
        return None, False
    takes = inspect.signature(in_background).parameters
    kept = {"cache_dir": graphs_dir} if graphs_dir is not None and "cache_dir" in takes else {}
    if assistant_model is None or hasattr(assistant_model.config, "target_layer_ids") or "assistant_model" not in takes:
        return in_background(model, **kept), False
    return in_background(model, assistant_model=assistant_model, **kept), True


def _assistant_kv(model, assistant_model):
    """ What a drafter that reads the target's keys and values needs around `generate`; nothing for the others. """
    if assistant_model is None or assistant_model.config.model_type not in GEMMA4_ASSISTANTS:
        return nullcontext()
    return only_accepted_kv(model, assistant_model)


@contextmanager
def _only_uncached_input(model):
    """
    While this is open, a forward of `model` reads only the tokens its KV cache does not hold yet.
    `generate` with an `assistant_model` passes the whole prompt in its first forward even when the
    cache it was given already covers part of it (transformers 5.23), which appends that part a second
    time and changes the reply. The last position says how long the whole sequence is, so what the cache
    does not hold is new. A forward that is right already is left alone.
    """
    def trim(_, args, kwargs=None):
        if kwargs is None:  # another thread's call, while torch has the hook but not yet that it takes `kwargs`
            return None
        ids, positions = kwargs.get("input_ids"), kwargs.get("position_ids")
        cache = kwargs.get(cache_argument())
        if ids is None or cache is None or positions is None:
            return None
        new = int(positions.flatten()[-1]) + 1 - int(cache.get_seq_length())
        if not 0 < new < ids.shape[1]:
            return None
        kwargs.update(input_ids=ids[:, -new:], position_ids=positions[..., -new:])
        return args, kwargs

    hook = model.register_forward_pre_hook(trim, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()


def _load_assistant_model(assistant_model: str, num_assistant_tokens: Optional[int], target, tokenizer, hub_kwargs: Dict[str, Any]):
    """
    What `generate` takes as `assistant_model` (SPEC S1.18): a DFlash checkpoint is read by our own
    `Qwen3AssistantModel`, anything else is an autoregressive model. `generate` verifies each
    block with the request's own sampler: `do_sample` is off and `_ExclusiveSampler` leaves one
    token selectable per position, so a drafted token is kept only if the target picks it too.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedConfig
    from .models.qwen3_assistant.configuration_qwen3_assistant import is_dflash

    # The revision names a commit of the target's repository, not of the assistant's.
    hub_kwargs = {**hub_kwargs, "revision": None}
    try:
        config = PreTrainedConfig.get_config_dict(assistant_model, **hub_kwargs)[0]
    except OSError:
        config = {}  # No config: reading it as an autoregressive model below says what is missing.
    if is_dflash(config):
        return _load_dflash_assistant(assistant_model, config, num_assistant_tokens, target, hub_kwargs)
    gemma4 = is_gemma4_assistant(config)
    if gemma4:
        _check_gemma4_assistant(assistant_model, config, target)
        if num_assistant_tokens is None:
            # On a CPU every drafted token costs, right or wrong. Elsewhere the length its authors chose.
            on_cpu = target.device.type == "cpu"
            num_assistant_tokens = 2 if on_cpu else _assistant_tokens_of(assistant_model, hub_kwargs)
    num_assistant_tokens = 4 if num_assistant_tokens is None else num_assistant_tokens
    if num_assistant_tokens < 1:
        raise ValueError(f"num_assistant_tokens must be at least 1, got {num_assistant_tokens}.")
    if AutoTokenizer.from_pretrained(assistant_model, **hub_kwargs).get_vocab() != tokenizer.get_vocab():
        raise ValueError(f"The drafter {assistant_model} does not have the target's vocabulary.")
    # Nine tenths of Gemma 4's drafter are its output table, of which a call reads one row in 64. torchnative can
    # leave it in the file, in the type it has there; the other weights get the target's afterwards.
    leave_table = _table_in_file() if gemma4 and str(target.dtype) == "torch.float32" and target.device.type == "cpu" else None
    loaded = AutoModelForCausalLM.from_pretrained(
        assistant_model, dtype="auto" if leave_table else target.dtype, **NO_HUB_CODE, **hub_kwargs)
    if leave_table is not None:
        leave_table(loaded, target.dtype)
    own, known = (model.config.get_text_config().vocab_size for model in (loaded, target))
    if own > known:
        raise ValueError(f"The drafter {assistant_model} can propose {own} token ids, the target knows {known}.")
    generation_config = loaded.generation_config
    generation_config.num_assistant_tokens = num_assistant_tokens
    # A fixed block: transformers would otherwise change its length, or cut it where the assistant is unsure.
    generation_config.num_assistant_tokens_schedule = "constant"
    generation_config.assistant_confidence_threshold = 0.0
    return loaded.to(target.device).eval()


def _check_gemma4_assistant(assistant_model: str, config: dict, target) -> None:
    """ A `ValueError` if this Gemma 4 drafter was made for another target. It reads the target's keys and values. """
    goal = target.config.get_text_config()
    if target.config.model_type not in TARGET_MODEL_TYPES:
        raise ValueError(f"The drafter {assistant_model} was made for a Gemma 4 model, not for {target.config.model_type}.")
    if config.get("backbone_hidden_size") != goal.hidden_size:
        raise ValueError(f"The drafter {assistant_model} was made for another target: "
                         f"hidden size {config.get('backbone_hidden_size')}, not {goal.hidden_size}.")


def _assistant_tokens_of(assistant_model: str, hub_kwargs: Dict[str, Any]) -> Optional[int]:
    """ The block length a drafter's own `generation_config.json` asks for, if it has one. """
    from transformers import GenerationConfig

    try:
        return GenerationConfig.from_pretrained(assistant_model, **hub_kwargs).num_assistant_tokens
    except OSError:
        return None


def _load_dflash_assistant(assistant_model: str, config: dict, num_assistant_tokens: Optional[int], target, hub_kwargs: Dict[str, Any]):
    """
    The DFlash checkpoint `assistant_model` for `target`, or a `ValueError` that says why it does not fit.
    A block may be shorter than the one it was trained with, not longer (section 5 of the paper).
    """
    from .models.qwen3_assistant import Qwen3AssistantConfig, Qwen3AssistantModel
    from .models.qwen3_assistant.modeling_qwen3_assistant import DFLASH_KEY_MAPPING

    config, goal = Qwen3AssistantConfig.from_dflash(assistant_model, config), target.config
    for name, own, other in (
        ("model type", "qwen3", goal.model_type),
        ("hidden size", config.hidden_size, goal.hidden_size),
        ("vocabulary size", config.vocab_size, goal.vocab_size),
        ("number of target layers", config.num_target_layers, goal.num_hidden_layers),
    ):
        if own != other:
            raise ValueError(f"The drafter {assistant_model} was made for another target: {name} {own}, not {other}.")
    most = config.block_size - 1
    num_assistant_tokens = most if num_assistant_tokens is None else num_assistant_tokens
    if not 1 <= num_assistant_tokens <= most:
        raise ValueError(f"num_assistant_tokens must be between 1 and {most} for {assistant_model}, got {num_assistant_tokens}.")
    config.block_size = num_assistant_tokens + 1  # the last accepted token comes first in a block
    loaded, report = Qwen3AssistantModel.from_pretrained(
        assistant_model, config=config, dtype=target.dtype, key_mapping=DFLASH_KEY_MAPPING, output_loading_info=True,
        use_safetensors=True, **NO_HUB_CODE, **hub_kwargs)
    wrong = {kind: sorted(map(str, report[kind])) for kind in ("missing_keys", "unexpected_keys", "mismatched_keys") if report[kind]}
    if wrong:
        raise ValueError(f"The tensors of {assistant_model} do not match a DFlash assistant: {wrong}.")
    return loaded.to(target.device).eval()


def memory_bytes(model, kv_cache_tokens: int = 0) -> int:
    """
    An estimate of a loaded model's memory: its parameters and buffers at their element size and
    torchnative's quantised weights, which are neither (its `QuantizedLinear`), at their block size, plus
    a paged KV cache of `kv_cache_tokens` tokens (keys and values, every layer, in the weights'
    dtype). Activations and allocator overhead are not counted.
    """
    tensors = list(model.parameters()) + list(model.buffers())
    weights = sum(t.numel() * t.element_size() for t in tensors)
    quantized = [m.qweight for m in model.modules() if getattr(m, "qweight", None) is not None]
    if quantized:
        import torch
        weights += sum(torch._C._quantized_nbytes(t) for t in quantized)
    config = getattr(model, "config", None)
    if not kv_cache_tokens or config is None:
        return weights
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    layers = getattr(config, "num_hidden_layers", None)
    heads = getattr(config, "num_attention_heads", None)
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // heads if heads and getattr(config, "hidden_size", None) else None)
    if not (layers and kv_heads and head_dim):
        return weights
    element = next((t.element_size() for t in tensors if t.is_floating_point()), 2)
    return weights + kv_cache_tokens * layers * 2 * kv_heads * head_dim * element


SPECULATION = ("off", "on", "auto")
# From 5.25 transformers by default replaces layers with kernels: code it looks up on the Hub and runs.
NO_HUB_CODE = dict(use_kernels=False)


class _DraftSpeeds:
    """
    Which requests draft with `speculation="auto"` (SPEC S1.18). Once it is known how fast replies come without
    the drafter, every request tries it, and a reply that it slows down goes on without it (`_Pace`). How many
    tokens are accepted depends on the text, so one such reply says little about the next. After several in a
    row the drafter rests for some requests, longer each time.
    """

    RETRY = 16  # every so many requests one runs without the drafter: the heat of the device and the load change
    TOKENS = 16  # a shorter reply says little about the speed

    def __init__(self):
        self._lock = threading.Lock()
        self._compiled = False
        self._clear()

    def _clear(self) -> None:
        self._plain: Optional[float] = None  # tokens per second without the drafter
        self._requests = self._given_up = self._resting = 0

    def are_of(self, compiled: bool) -> None:
        """ Start anew when the compiled model takes over: what was timed before says nothing about it. """
        with self._lock:
            if compiled != self._compiled:
                self._compiled = compiled
                self._clear()

    def plain(self) -> Optional[float]:
        with self._lock:
            return self._plain

    def drafting_is_next(self) -> bool:
        with self._lock:
            if self._plain is None:
                return False
            self._requests += 1
            if self._resting:
                self._resting -= 1
                return False
            return self._requests % self.RETRY != 0

    def drafted(self, gave_up: bool) -> None:
        """ A drafting reply was long enough to tell: whether it went on without the drafter. """
        with self._lock:
            self._given_up = self._given_up + 1 if gave_up else 0
            self._resting = min(2 ** self._given_up - 2, self.RETRY - 2) if gave_up else 0  # 0, 2, 6, 14, 14, ...

    def timed(self, chunks, tokenizer, alone) -> Generator[str, None, None]:
        """ `chunks` of a reply without the drafter, unchanged; timed from the first to the last if it ran alone. """
        first = last = None
        later = []
        for chunk in chunks:
            last = time.perf_counter()
            if first is None:
                first = last
            else:
                later.append(chunk)
            yield chunk
        if not later or last <= first or not alone():
            return
        tokens = len(tokenizer("".join(later), add_special_tokens=False)["input_ids"])
        if tokens >= self.TOKENS:
            with self._lock:
                speed = tokens / (last - first)
                self._plain = speed if self._plain is None else (speed + self._plain) / 2


class _Pace:
    """
    Whether a drafting reply is slower than one without the drafter. transformers' own settings do not say:
    `num_assistant_tokens_schedule` never goes below one token, and Gemma 4's drafting ignores it and
    `assistant_confidence_threshold` both.
    """

    def __init__(self, plain_speed: float):
        self.plain_speed, self.known, self.gave_up, self._start = plain_speed, False, False, None

    def gives_up(self, length: int) -> bool:
        """ Called after each block with the length of the sequence. """
        now = time.perf_counter()
        if self.gave_up:
            return False  # the reply runs without the drafter already
        if self._start is None:  # the prompt's pass is not the drafter's doing
            self._start = now, length
            return False
        tokens = length - self._start[1]
        self.known = tokens >= _DraftSpeeds.TOKENS
        self.gave_up = self.known and tokens < self.plain_speed * (now - self._start[0])
        return self.gave_up


class _PartStreamer:
    """ `streamer` for one of the two `generate` calls of a reply, so that it sees one prompt and one end. """

    def __init__(self, streamer, goes_on=lambda: False, first=True):
        self._streamer, self._goes_on, self._skip = streamer, goes_on, not first

    def put(self, value):
        if self._skip:  # `generate` puts what it was given first
            self._skip = False
        else:
            self._streamer.put(value)

    def end(self):
        if not self._goes_on():
            self._streamer.end()


class _Gate:
    """
    Shared/exclusive access to the model. Batched requests share it; an exclusive request waits
    until no batched request runs (and the batching loop has stopped), and holds off new ones.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._shared = 0
        self._shared_waiting = 0
        self._exclusive = False
        self._exclusive_waiting = 0
        self._visits = 0

    def look(self) -> Tuple[int, bool]:
        """ How many requests have come so far, and whether the model is free now. """
        with self._cond:
            return self._visits, not (self._exclusive or self._shared or self._exclusive_waiting)

    def batch_waits(self) -> bool:
        """ Whether a batched request waits for nothing but the exclusive request that runs now. """
        with self._cond:
            return self._shared_waiting > 0 and self._exclusive_waiting == 0

    @contextmanager
    def at_once(self):
        """ `exclusive` for a holder that finds the gate free; for any other one nothing, and it gives None. """
        with self._cond:
            free = not (self._exclusive or self._shared or self._exclusive_waiting or self._shared_waiting)
            if free:
                self._visits += 1
                self._exclusive = True
        if not free:
            yield None
            return
        with self._held() as share:
            yield share

    @contextmanager
    def exclusive(self, timeout: Optional[float] = None):
        """
        Wait up to `timeout` seconds (None: without a limit) for the gate, else raise `ModelBusy`.
        Gives a function that makes the holder the first sharer (its arguments are those of `shared`)
        without letting go of the gate in between, so it neither waits nor times out a second time.
        """
        with self._cond:
            self._visits += 1
            self._exclusive_waiting += 1
            try:
                taken = self._cond.wait_for(lambda: not self._exclusive and self._shared == 0, timeout)
            finally:
                self._exclusive_waiting -= 1
                self._cond.notify_all()  # sharers queued behind this waiter may go now if it gave up
            if not taken:
                raise ModelBusy(f"server busy: the model was not free within {timeout:g}s.")
            self._exclusive = True
        with self._held() as share:
            yield share

    @contextmanager
    def _held(self):
        leave = None

        def share(on_first, on_last):
            nonlocal leave
            with self._cond:
                on_first()
                self._exclusive, self._shared, leave = False, 1, on_last
                self._cond.notify_all()

        try:
            yield share
        finally:
            if leave is not None:
                self._leave(leave)
            else:
                with self._cond:
                    self._exclusive = False
                    self._cond.notify_all()

    @contextmanager
    def shared(self, on_first, on_last, timeout: Optional[float] = None):
        """
        `on_first` runs when the first sharer enters, `on_last` when the last one leaves (under the
        lock). Waits up to `timeout` seconds (None: without a limit), else raises `ModelBusy`.
        """
        with self._cond:
            self._visits += 1
            self._shared_waiting += 1
            try:
                free = self._cond.wait_for(lambda: not self._exclusive and self._exclusive_waiting == 0, timeout)
            finally:
                self._shared_waiting -= 1
            if not free:
                raise ModelBusy(f"server busy: the model was not free within {timeout:g}s.")
            if self._shared == 0:
                on_first()
            self._shared += 1
        try:
            yield
        finally:
            self._leave(on_last)

    def _leave(self, on_last):
        with self._cond:
            self._shared -= 1
            if self._shared == 0:
                try:
                    on_last()
                finally:
                    self._cond.notify_all()


class _ReplyText:
    """ The text of a reply whose tokens arrive bit by bit, as the chunks that have not been given out yet. """

    def __init__(self, tokenizer):
        self.tokenizer, self.sent = tokenizer, ""

    def more(self, tokens: List[int], done: bool = False) -> Generator[str, None, None]:
        """ `tokens` are all of the reply so far. """
        text, sent = self.tokenizer.decode(tokens, skip_special_tokens=True), self.sent
        # Hold back an incomplete UTF-8 sequence until its next token arrives.
        if (done or not text.endswith("\ufffd")) and text.startswith(sent) and len(text) > len(sent):
            self.sent = text
            yield text[len(sent):]


class _TokenStreamer:
    """ A `streamer` for `generate` that hands the generated tokens to another thread, a list per step. """

    def __init__(self):
        self._steps: queue.Queue = queue.Queue()
        self._prompt = True

    def put(self, value):
        if self._prompt:  # `generate` puts the prompt first
            self._prompt = False
        else:
            self._steps.put(value.flatten().tolist())

    def end(self):
        self._steps.put(None)

    def __iter__(self):
        return iter(self._steps.get, None)


class _BatchingUnavailable(Exception):
    pass


class _Turn:
    """
    Who goes first when a request moves into the batch because another one came. The batch reads its prompts in the
    order they come, and the one that moves in must be read again: so a shorter one goes before it, a longer one after.
    """

    most = 0.5  # seconds to wait for the other one, whose thread may be slow

    def __init__(self, length: int):
        self.length = length
        self._other, self._in = threading.Event(), threading.Event()

    @contextmanager
    def other(self, length: int):
        """ Around the other request's entry. """
        if length > self.length:
            self._other.set()
            self._in.wait(self.most)
        try:
            yield
        finally:
            self._other.set()

    @contextmanager
    def moving(self):
        """ Around the entry of the one that moves in. """
        self._other.wait(self.most)
        try:
            yield
        finally:
            self._in.set()


class _Batcher:
    """
    One `ContinuousBatchingManager` per engine.

    The manager's loop runs only while batched requests are in flight. When the last one leaves,
    the loop stops (its paged KV cache is kept for the next session) and the model's original
    attention implementation is restored, so `model.generate` works again on the exclusive path.
    """

    def __init__(
        self, model, tokenizer, gate: _Gate, *, attn_implementation: str, kv_cache_tokens: int, page_size: int,
        max_batch_tokens: int, max_batch_requests: int,
    ):
        from transformers import ContinuousBatchingConfig, GenerationConfig

        if attn_implementation not in PAGED_ATTENTION:
            raise ValueError(f"attn_implementation must be one of {sorted(PAGED_ATTENTION)}, got {attn_implementation!r}.")
        if not hasattr(model, "init_continuous_batching"):
            raise _BatchingUnavailable(f"{type(model).__name__} has no continuous-batching support in transformers.")
        if model.device.type == "cpu":
            try:
                import psutil  # noqa: F401  transformers sizes the CPU cache from it
            except ImportError as e:
                raise _BatchingUnavailable("psutil is not installed; transformers cannot size a CPU KV cache.") from e

        self.model = model
        self.tokenizer = tokenizer
        self._gate = gate
        self._paged = PAGED_ATTENTION[attn_implementation]
        self._original = model.config._attn_implementation
        self.kv_cache_tokens = kv_cache_tokens
        self.queue_timeout: Optional[float] = None  # the engine sets it: how long a request waits for the gate

        eos = model.generation_config.eos_token_id
        self._eos = eos if eos is not None else tokenizer.eos_token_id
        self.eos_tokens = set() if self._eos is None else set(self._eos if isinstance(self._eos, (list, tuple)) else [self._eos])
        generation_config = GenerationConfig(do_sample=False, eos_token_id=self._eos, max_new_tokens=256)
        cb_config = ContinuousBatchingConfig(
            page_size=page_size,
            num_blocks=max(1, -(-kv_cache_tokens // page_size)),
            max_batch_tokens=max_batch_tokens,
            max_requests_per_batch=max_batch_requests,
            max_blocks_per_request=0,  # the block-table decode path is flash-attention on CUDA only
            max_memory_percent=0.9,
            allow_block_sharing=False,  # prefix reuse would make a reply depend on earlier requests
            use_cuda_graph=False,  # no CUDA graphs, streams or compile: the same code runs on torchnative
            use_async_batching=False,
            default_compile_level=0,
        )

        self._set_attention(self._paged)
        try:
            switched = model.config._attn_implementation
            if switched != self._paged and switched == self._paged.split("|", 1)[1]:
                # a model whose config rewrites a `paged|` name to the plain one: use what it chose
                self._paged = switched
            if switched != self._paged:
                raise _BatchingUnavailable(f"{type(model).__name__} cannot switch to {self._paged} attention.")
            self.manager = model.init_continuous_batching(
                generation_config=generation_config, continuous_batching_config=cb_config
            )
            self.manager.logit_processor = _sampling_processors()
            self.manager.warmup()  # creates the batch processor and allocates the paged KV cache now
            if attn_implementation == "sdpa_paged":
                attend_to_own_keys(self._paged_cache(), model.config)
        except _BatchingUnavailable:
            raise
        except Exception as e:
            raise _BatchingUnavailable(f"could not set up continuous batching: {e!r}") from e
        finally:
            self._set_attention(self._original)

        self._queues: Dict[str, queue.Queue] = {}
        self._queues_lock = threading.Lock()
        self._dispatcher: Optional[threading.Thread] = None
        self.moving: Optional[_Turn] = None  # a request moves in, and the next one that comes sorts itself in

    def _paged_cache(self):
        return getattr(getattr(self.manager, "batch_processor", None), "cache", None)

    def fits(self, total_tokens: int) -> bool:
        """ Whether one request of this many tokens fits in the paged KV cache by itself. """
        return total_tokens <= self.kv_cache_tokens

    def close(self):
        with self._gate.exclusive():  # waits until no batched request runs and the loop has stopped
            self.manager.destroy()
            self.manager.batch_processor = None  # drops the paged KV cache
            self.model.destroy_cached_continuous_batching_manager()

    # ------------------------------------------------------------------------------------------ #

    def _set_attention(self, implementation: str):
        if self.model.config._attn_implementation != implementation:
            self.model.set_attn_implementation(implementation)

    def start(self):
        """ First batched request: switch to paged attention and start the loop and the dispatcher. """
        self._set_attention(self._paged)
        try:
            self.manager.start()
        except BaseException:
            self._set_attention(self._original)
            raise
        self._dispatcher = threading.Thread(target=self._dispatch, args=(self.manager,), daemon=True)
        self._dispatcher.start()

    def stop(self):
        """ Last batched request left: stop the loop (keeping its cache) and restore the attention. """
        try:
            self.manager.stop(block=True, keep_for_next_session=True)
            if self._dispatcher is not None:
                self._dispatcher.join()
                self._dispatcher = None
        finally:
            forget(self._paged_cache())
            self._set_attention(self._original)

    def _dispatch(self, manager):
        """ Route the manager's outputs to the queue of the request they belong to. """
        while True:
            result = manager.get_result(timeout=0.1)
            if result is None:
                if not manager.is_running():
                    return
                continue
            with self._queues_lock:
                target = self._queues.get(result.request_id)
            if target is not None:
                target.put(result)

    def stream(self, input_ids, max_new_tokens, params, cancel) -> Generator[str, None, None]:
        with self._gate.shared(self.start, self.stop, self.queue_timeout):
            yield from self.run(input_ids, max_new_tokens, params, cancel, _ReplyText(self.tokenizer))

    def run(self, input_ids, max_new_tokens, params, cancel, reply, before=(), turn=None) -> Generator[str, None, None]:
        """
        One request of a sharer of the gate. `before`: the tokens of the reply that `input_ids` ends with,
        generated elsewhere; `reply` knows how much of their text was given out. `turn`: it moves in with this.
        """
        request_id = _next_request_id()
        with self._queues_lock:
            outputs = self._queues[request_id] = queue.Queue()
        finished = False
        if before and params["seed"] >= 0:
            _SAMPLER_STATE.skip(request_id, params["seed"], len(before))
        try:
            if turn is not None:
                entry = turn.moving()
            else:
                turn, self.moving = self.moving, None
                entry = turn.other(len(input_ids)) if turn is not None else nullcontext()
            with entry:
                added = self.manager.add_request(
                    input_ids=list(input_ids),
                    request_id=request_id,
                    max_new_tokens=max_new_tokens,
                    streaming=True,
                    eos_token_id=self._eos,
                    **params,
                )
            if added is None:
                raise RuntimeError("The continuous-batching loop did not accept the request.")

            while True:
                if cancel is not None and cancel.is_set():
                    break
                try:
                    result = outputs.get(timeout=0.05)
                except queue.Empty:
                    if not self.manager.is_running():
                        raise RuntimeError("The continuous-batching loop stopped before the request finished.")
                    continue
                if result.error is not None:
                    finished = True  # failed requests are already out of the batch
                    raise RuntimeError(f"Generation failed: {result.error}")
                done = result.is_finished()
                yield from reply.more([*before, *result.generated_tokens], done)
                if done:
                    finished = True
                    break
        finally:
            if not finished:
                self.manager.cancel_request(request_id)
            with self._queues_lock:
                self._queues.pop(request_id, None)
            _SAMPLER_STATE.forget(request_id)


# --------------------------------------------------------------------------------------------- #
# Per-request sampling inside the batch.
#
# transformers' own continuous-batching sampler (`ModelRunner._sample`) draws every row of the
# batch with one `torch.multinomial` on the global RNG, seeded once per manager. A request's
# sample therefore depends on its neighbours and its row position, and there is no per-request
# seed. Gemstone runs the manager greedily (`do_sample=False`, so it takes an argmax) and does the
# sampling in these per-request logits processors instead: the last one draws each row's token
# from that request's own random stream (`random.Random(seed)`) and leaves only that token
# selectable. The stream is plain Python, so it needs no torch RNG (torchnative has no
# `torch.Generator` yet). A filter that is an identity for the whole batch is skipped (`_NEUTRAL`,
# #74): a greedy batch runs none of them.
# --------------------------------------------------------------------------------------------- #

def _sampling_processors():
    from transformers import LogitsProcessorList
    from transformers.generation.continuous_batching.cb_logits_processors import (
        ContinuousBatchingLogitsProcessorList,
    )

    processors = [cls() for cls in _SAMPLERS]
    *filters, draw = processors
    draw.filters = filters
    for processor in filters:
        processor.draw = draw
    batch = ContinuousBatchingLogitsProcessorList(LogitsProcessorList(processors), per_request_processors=False)
    batch.tensors_required = len(processors)  # one int32 argument row per processor
    batch.do_processing = True
    return batch


class _SamplerState:
    """ The uniform draws of each seeded request, generated from its seed, indexed by token. """

    def __init__(self):
        self._lock = threading.Lock()
        self._draws: Dict[str, tuple] = {}

    def draw(self, request_id: str, seed: int, index: int) -> float:
        with self._lock:
            entry = self._draws.get(request_id)
            if entry is None:
                entry = self._draws[request_id] = (random.Random(seed), [])
            generator, draws = entry
            while len(draws) <= index:
                draws.append(generator.random())
            return draws[index]

    def skip(self, request_id: str, seed: int, count: int):
        """ The first `count` draws of this seed are used up: the request's first token takes the next one. """
        generator = random.Random(seed)
        for _ in range(count):
            generator.random()
        with self._lock:
            self._draws[request_id] = (generator, [])

    def forget(self, request_id: str):
        with self._lock:
            self._draws.pop(request_id, None)


_SAMPLER_STATE = _SamplerState()
_REQUEST_IDS = itertools.count(1)
_REQUEST_IDS_LOCK = threading.Lock()


def _next_request_id() -> str:
    """ A batched request's id, unique across engines because the sampler state is shared. Drawn
    under a lock: itertools.count is not documented as atomic without the GIL (#180). """
    with _REQUEST_IDS_LOCK:
        return f"gemstone-{next(_REQUEST_IDS)}"


# The filters and the draw, shared by the batch's processors and the exclusive path's sampler so
# both pick the same token for the same seed. Each takes `scores` [B, V] and a [B, 1] argument.

def _temperature(scores, temperature):
    return scores / temperature


def _top_k(scores, k, largest=None):
    """
    `largest` is the largest k of the batch as a Python int (0: a row is off; None: read it from
    `k`). Below the vocabulary size, each row's threshold comes from a partial selection of that
    many values (`torch.topk`) instead of a sort of the whole row: the k-th largest value is the
    same either way, so the result is identical (#74).
    """
    import torch

    vocab = scores.size(-1)
    k = k.to(torch.int64)
    k = torch.where(k <= 0, torch.full_like(k, vocab), k.clamp(max=vocab))  # 0 = off
    if largest is None:
        largest = int(k.max().item())
    if 0 < largest < vocab:
        top = torch.topk(scores, largest, dim=-1, largest=True, sorted=True)[0]
    else:
        top = torch.sort(scores, dim=-1, descending=True)[0]
    thresholds = top.gather(-1, k - 1)
    return scores.masked_fill(scores < thresholds, float("-inf"))


def _top_p(scores, top_p):
    import torch

    sorted_logits, sorted_indices = torch.sort(scores, descending=False, dim=-1)
    cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    remove = (cumulative <= 1 - top_p) & (top_p < 1)
    remove[..., -1:] = False  # always keep the most likely token
    remove = remove.scatter(-1, sorted_indices, remove)
    return scores.masked_fill(remove, float("-inf"))


def _min_p(scores, min_p):
    probs = scores.softmax(dim=-1)
    remove = probs < min_p * probs.amax(dim=-1, keepdim=True)  # not .max().values: see #279
    return scores.masked_fill(remove, float("-inf"))


def _typical_p(scores, mass):
    """ Locally typical sampling, as transformers' TypicalLogitsWarper (1 = off). """
    import torch

    normalized = torch.nn.functional.log_softmax(scores, dim=-1)
    entropy = -(normalized * normalized.exp()).nansum(-1, keepdim=True)
    shifted = torch.abs(-normalized - entropy)
    sorted_shifted, sorted_indices = torch.sort(shifted, descending=False, dim=-1)
    cumulative = scores.gather(-1, sorted_indices).softmax(dim=-1).cumsum(dim=-1)
    last = (cumulative < mass).sum(dim=-1, keepdim=True).clamp(max=scores.size(-1) - 1)
    remove = sorted_shifted > sorted_shifted.gather(-1, last)
    remove[..., :1] = False  # always keep the most typical token
    remove = remove & (mass < 1)
    remove = remove.scatter(-1, sorted_indices, remove)
    return scores.masked_fill(remove, float("-inf"))


def _draw(scores, u):
    """ Inverse-CDF draw with each row's uniform number `u`; a negative `u` leaves the row as is. """
    import torch

    probs = scores.softmax(dim=-1)
    cdf = probs.cumsum(dim=-1)
    target = u.clamp(min=0.0, max=1.0 - 2.0**-24) * cdf[..., -1:]
    # First token whose cumulative probability exceeds the target: it has non-zero probability.
    token = (cdf <= target).sum(dim=-1, keepdim=True).clamp(max=scores.size(-1) - 1)
    chosen = torch.full_like(scores, float("-inf")).scatter(-1, token, 0.0)
    return torch.where(u < 0, scores, chosen)


def _sample(scores, u, largest_k, temperature=None, top_k=None, top_p=None, min_p=None):
    """
    `_draw` after `_temperature`, `_top_k`, `_top_p` and `_min_p`, on the leading candidates of each
    row instead of the whole vocabulary: the filters only ever keep the most likely tokens, so they
    need the few largest scores in order and not a sort of the row.

    Each argument is a [B, 1] tensor, or None where it is neutral for the whole batch; `largest_k`
    is the batch's largest k (0: a row that draws has none). A row that draws needs top_k, top_p or
    min_p (`_from_candidates`). The candidates are enough once the last of them is filtered out:
    then so is every token after it. Until then more are taken, up to the vocabulary.

    The token is the one the filters give in turn, except where a probability sum falls within
    float rounding of `top_p` or of the drawn number (the sums are over fewer terms here).
    """
    import torch

    vocab = scores.size(-1)
    greedy = u < 0
    mass = None
    count = min(vocab, largest_k + 1 if largest_k > 0 else _FIRST_CANDIDATES)
    while True:
        values, tokens = torch.topk(scores, count, dim=-1, largest=True, sorted=True)
        if temperature is not None:
            values = values / temperature
        keep = torch.isfinite(values)
        more = torch.zeros_like(greedy)  # top_k keeps tokens that are not among the candidates yet
        if top_k is not None:
            k = torch.where(top_k <= 0, torch.full_like(top_k, count), top_k.clamp(max=count)).to(torch.int64)
            # As `_top_k`: every token that ties with the k-th largest stays. A k beyond the
            # candidates (another row's k is smaller, or off) keeps all of them.
            keep = keep & (values >= values.gather(-1, k - 1))
            more = (top_k > 0) & keep[..., -1:]
        weights = (values - values[..., :1]).exp() * keep  # relative to the most likely token
        if top_p is not None:
            total = weights.sum(dim=-1, keepdim=True)
            if largest_k <= 0:  # a row without top_k shares its probability with all its tokens
                if mass is None:
                    whole = scores if temperature is None else scores / temperature
                    mass = 1.0 / whole.softmax(dim=-1).amax(dim=-1, keepdim=True)
                total = mass if top_k is None else torch.where(top_k <= 0, mass, total)
            before = weights.cumsum(dim=-1) - weights  # of the tokens more likely than this one
            inside = (before < top_p * total) | (top_p >= 1)
            inside[..., :1] = True  # always keep the most likely token
            keep = keep & inside
        if min_p is not None:
            keep = keep & (weights >= min_p)
        if count == vocab or bool((greedy | ~(more | keep[..., -1:])).all()):
            break
        count = min(vocab, count * 8)
    # The draw is over the kept tokens in the order of the vocabulary, as `_draw`'s.
    tokens, order = torch.sort(tokens, dim=-1)
    cdf = (weights * keep).gather(-1, order).cumsum(dim=-1)
    target = u.clamp(min=0.0, max=1.0 - 2.0**-24) * cdf[..., -1:]
    place = (cdf <= target).sum(dim=-1, keepdim=True).clamp(max=count - 1)
    chosen = torch.full_like(scores, float("-inf")).scatter(-1, tokens.gather(-1, place), 0.0)
    return torch.where(greedy, scores, chosen) if bool(greedy.any()) else chosen


# How many candidates `_sample` takes first when no top_k says how many there are.
_FIRST_CANDIDATES = 64


def _from_candidates(top_k, top_p, min_p) -> bool:
    """ Whether a request that draws keeps only its most likely tokens, so `_sample` can serve it. """
    return not (_NEUTRAL["top_k"](top_k) and _NEUTRAL["top_p"](top_p) and _NEUTRAL["min_p"](min_p))


class _ExclusiveSampler:
    """
    The exclusive path's sampler: a transformers logits processor for a greedy `generate` that
    applies the batch's filters in the batch's order (temperature, top_k, top_p, min_p), then
    typical_p, which only the exclusive path serves, and leaves selectable only the token drawn
    with the request's own uniform numbers (`random.Random(seed)`, indexed by generated token).
    """

    def __init__(self, temperature, top_k, top_p, min_p, typical_p, seed, prompt_length):
        self.args = (temperature, top_k, top_p, min_p, typical_p)
        self.random, self.draws = random.Random(seed), []
        self.prompt_length = prompt_length

    def uniform(self, index: int) -> float:
        while len(self.draws) <= index:
            self.draws.append(self.random.random())
        return self.draws[index]

    def __call__(self, input_ids, scores):
        import torch

        temperature, top_k, top_p, min_p, typical_p = self.args
        rows = scores.size(0)

        def arg(value, dtype=torch.float32):
            return torch.full((rows, 1), value, dtype=dtype, device=scores.device)

        u = arg(self.uniform(input_ids.size(-1) - self.prompt_length))
        if typical_p >= 1.0 and _from_candidates(top_k, top_p, min_p):
            return _sample(
                scores, u, top_k,
                temperature=None if _NEUTRAL["temperature"](temperature) else arg(temperature),
                top_k=None if _NEUTRAL["top_k"](top_k) else arg(top_k, torch.int64),
                top_p=None if _NEUTRAL["top_p"](top_p) else arg(top_p),
                min_p=None if _NEUTRAL["min_p"](min_p) else arg(min_p),
            )
        # A filter at its neutral value is an identity (`_NEUTRAL`) and is skipped (#74).
        if not _NEUTRAL["temperature"](temperature):
            scores = _temperature(scores, arg(temperature))
        if not _NEUTRAL["top_k"](top_k):
            scores = _top_k(scores, arg(top_k, torch.int64), top_k)
        if not _NEUTRAL["top_p"](top_p):
            scores = _top_p(scores, arg(top_p))
        if not _NEUTRAL["min_p"](min_p):
            scores = _min_p(scores, arg(min_p))
        if typical_p < 1.0:
            scores = _typical_p(scores, arg(typical_p))
        return _draw(scores, u)


def _define_samplers():
    import torch
    from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessor

    def as_float(values):
        return torch.tensor(values, dtype=torch.float32, device="cpu").view(dtype=torch.int32)

    def float_arg(tensor_arg, rows):
        return tensor_arg[:rows].view(dtype=torch.float32).unsqueeze(-1)  # [B, 1]

    class Filter(ContinuousBatchingLogitsProcessor):
        """
        One per-request filter of the batch. The manager calls `prepare_tensor_args` for the rows
        of a step before its forward and `__call__` on their scores after it, from its one loop
        thread (`use_async_batching=False`), so what `prepare_tensor_args` records describes the
        batch `__call__` then sees. `neutral` is True when every row's argument makes the filter
        an identity (`_NEUTRAL`): the call then returns the scores untouched instead of running a
        sort, a softmax or a cumulative sum over the whole vocabulary for nothing (#74). A greedy
        batch (`_GREEDY`) skips all five filters.
        """
        ignored_kwargs = ()
        neutral = False
        draw = None  # in a batch, the `Draw` that may do this filter's work (`Draw.together`)
        argument = None

        def left_to_draw(self, tensor_arg):
            """ Whether `Draw` applies this filter itself; it is then handed the argument. """
            if self.draw is None or not self.draw.together:
                return False
            self.argument = None if self.neutral else tensor_arg
            return True

        def values(self, requests, default):
            name = next(iter(self.supported_kwargs))
            values = [r.state.logit_processor_kwargs.get(name, default) for r in requests]
            self.neutral = all(_NEUTRAL[name](value) for value in values)
            return values

    class Temperature(Filter):
        supported_kwargs = {"temperature": float}

        def fill_defaults(self, int32_tensor):
            int32_tensor.copy_(torch.ones_like(int32_tensor, dtype=torch.float32).view(dtype=torch.int32))

        def prepare_tensor_args(self, requests):
            return as_float(self.values(requests, 1.0))

        def __call__(self, scores, tensor_arg):
            if self.left_to_draw(tensor_arg) or self.neutral:
                return scores
            return _temperature(scores, float_arg(tensor_arg, scores.size(0)))

    class TopK(Filter):
        supported_kwargs = {"top_k": int}
        largest = 0  # the batch's largest k (0: a row is off), for `_top_k`'s partial selection

        def fill_defaults(self, int32_tensor):
            int32_tensor.fill_(0)

        def prepare_tensor_args(self, requests):
            ks = [int(k) for k in self.values(requests, 0)]
            self.largest = 0 if any(k <= 0 for k in ks) else max(ks, default=0)
            return torch.tensor(ks, dtype=torch.int32, device="cpu")

        def __call__(self, scores, tensor_arg):
            if self.left_to_draw(tensor_arg) or self.neutral:
                return scores
            return _top_k(scores, tensor_arg[: scores.size(0)].unsqueeze(-1), self.largest)

    class TopP(Filter):
        supported_kwargs = {"top_p": float}

        def fill_defaults(self, int32_tensor):
            int32_tensor.copy_(torch.ones_like(int32_tensor, dtype=torch.float32).view(dtype=torch.int32))

        def prepare_tensor_args(self, requests):
            return as_float(self.values(requests, 1.0))

        def __call__(self, scores, tensor_arg):
            if self.left_to_draw(tensor_arg) or self.neutral:
                return scores
            return _top_p(scores, float_arg(tensor_arg, scores.size(0)))

    class MinP(Filter):
        supported_kwargs = {"min_p": float}

        def fill_defaults(self, int32_tensor):
            int32_tensor.copy_(torch.zeros_like(int32_tensor, dtype=torch.float32).view(dtype=torch.int32))

        def prepare_tensor_args(self, requests):
            return as_float(self.values(requests, 0.0))

        def __call__(self, scores, tensor_arg):
            if self.left_to_draw(tensor_arg) or self.neutral:
                return scores
            return _min_p(scores, float_arg(tensor_arg, scores.size(0)))

    class Draw(Filter):
        """ Inverse-CDF draw with the request's own uniform number; a negative seed means greedy. """
        supported_kwargs = {"seed": int}
        filters = ()  # in a batch, the four filters before this one
        together = False  # whether this step's filters and draw are one `_sample`

        def fill_defaults(self, int32_tensor):
            int32_tensor.copy_(torch.full_like(int32_tensor, -1.0, dtype=torch.float32).view(dtype=torch.int32))

        def prepare_tensor_args(self, requests):
            uniforms = []
            for r in requests:
                state = r.state
                seed = state.logit_processor_kwargs.get("seed", -1)
                if _NEUTRAL["seed"](seed):
                    uniforms.append(-1.0)
                    continue
                # Index of the token being drawn. A request the cache had to evict restarts with its
                # tokens so far folded into the prompt; count them so its draws stay aligned.
                true_prompt = getattr(state, "_true_initial_tokens", 0)
                folded = len(state.initial_tokens) - true_prompt if true_prompt else 0
                index = state.generated_len() + folded
                uniforms.append(_SAMPLER_STATE.draw(state.request_id, seed, index))
            self.neutral = all(u < 0 for u in uniforms)
            drawing = [r.state.logit_processor_kwargs for r, u in zip(requests, uniforms) if u >= 0]
            self.together = bool(self.filters) and bool(drawing) and all(
                _from_candidates(kwargs.get("top_k", 0), kwargs.get("top_p", 1.0), kwargs.get("min_p", 0.0))
                for kwargs in drawing
            )
            ks = [int(kwargs.get("top_k", 0)) for kwargs in drawing]
            self.largest = 0 if any(k <= 0 for k in ks) else max(ks, default=0)
            return as_float(uniforms)

        def __call__(self, scores, tensor_arg):
            if self.neutral:
                return scores
            rows = scores.size(0)
            if self.together:
                temperature, top_k, top_p, min_p = (f.argument for f in self.filters)
                return _sample(
                    scores, float_arg(tensor_arg, rows), self.largest,
                    temperature=None if temperature is None else float_arg(temperature, rows),
                    top_k=None if top_k is None else top_k[:rows].unsqueeze(-1).to(torch.int64),
                    top_p=None if top_p is None else float_arg(top_p, rows),
                    min_p=None if min_p is None else float_arg(min_p, rows),
                )
            return _draw(scores, float_arg(tensor_arg, rows))

    return [Temperature, TopK, TopP, MinP, Draw]


class _LazySamplers:
    """ The sampler classes, defined on first use so importing this module does not import torch. """

    def __init__(self):
        self._classes = None

    def __iter__(self):
        if self._classes is None:
            self._classes = _define_samplers()
        return iter(self._classes)


_SAMPLERS = _LazySamplers()


class _PhaseTimer:
    """ Seconds spent in each phase of a load, for the load log line (#284). """

    def __init__(self):
        self._start = self._last = time.perf_counter()
        self._phases: list[tuple[str, float]] = []

    def mark(self, name: str) -> None:
        """ Close the phase `name`, which ran since the previous mark. """
        now = time.perf_counter()
        self._phases.append((name, now - self._last))
        self._last = now

    def __str__(self) -> str:
        parts = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in self._phases)
        return f"in {self._last - self._start:.1f}s: {parts}"


def check_device(device: str) -> None:
    """
    Refuse a device the installed torch cannot use, before any weights load (SPEC S1.17), naming the
    device and, for CUDA, the install that provides it.
    """
    import torch

    kind = str(device).split(":")[0]
    if kind == "cuda" and not torch.cuda.is_available():
        built = getattr(torch.version, "cuda", None)
        why = "no CUDA GPU is visible" if built else "this torch has no CUDA support"
        raise ValueError(f"Device {device!r} is not available: {why}. "
                         f"Install CUDA torch with `uv sync --python 3.15t --extra cuda` on a machine with an NVIDIA GPU.")
    if kind == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError(f"Device {device!r} is not available: mps needs Apple silicon and a torch built with MPS.")


def _use_torchnative_quantizers() -> bool:
    """
    Have torchnative, where it is this torch, take the packed weights of a checkpoint that transformers would
    unpack in every forward (Gemma 4's QAT checkpoints). PyTorch, and a torchnative without it, load as before.
    Returns whether it does.
    """
    try:
        import torchnative.quant.hf  # noqa: F401  (registers with transformers)
    except ImportError:
        return False
    return True


def _table_in_file():
    """ torchnative's `table_in_file`, or None where this torch has none. """
    try:
        from torchnative.compile.drafter import table_in_file
    except ImportError:
        return None
    return table_in_file


def _is_gemma_qat(config: Dict[str, Any]) -> bool:
    """ Whether a checkpoint's config, as published, says that its weights are packed as Gemma 4's QAT ones are. """
    quantization = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config") or {}
    return quantization.get("quant_method") == "gemma"


def _quantization_config(name: str):
    """ Quantisation through transformers' HfQuantizer slot (SPEC S1.16). Only torchnative provides one. """
    try:
        from torchnative.quant import FORMATS, TorchnativeConfig
    except ImportError as e:
        raise ValueError(f"Quantisation '{name}' needs torchnative (uv sync --extra torchnative).") from e
    formats = [f for f in FORMATS() if f not in ("f32", "f16", "bf16")]
    if name not in formats:
        raise ValueError(f"Quantisation '{name}' is not a torchnative format; use one of: {', '.join(formats)}.")
    return TorchnativeConfig(name)
