"""Gemstone's on-device Python (#42, SPEC S3.1).

The engine is `gemstone_engine`: the app's copy of `api/src/main` without the server-only files
(`app/src/androidMain/python-engine-excludes.txt`). `configure`, `models`, `prepare`, `release_memory`, `offers`, `pull`, `pull_plan`, `pull_steps`, `delete` and `chat` are its `inapp` entry
point. `load_check` and `model_check` are the step 1 and step 3 device checks.

`typedpythonCheck` checks this file before the app's Python is built, hence the annotations.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the engine is imported by the first call, not with this module
    from collections.abc import Iterator

    from gemstone_engine.registry import Registry


def configure(models_dir: str | None = None, *, max_memory: int | str | None = None, max_loaded: int = 1,
              threads: int | None = None, device: str | None = None,
              quantization: str | dict[str, str | None] | None = None, speculation: str | None = None) -> Registry:
    """`gemstone_engine.inapp.configure`: the app's model directory, residency limits, threads, device, format."""
    from gemstone_engine import inapp

    return inapp.configure(models_dir, max_memory=max_memory, max_loaded=max_loaded, threads=threads, device=device,
                           quantization=quantization, speculation=speculation)


def models() -> list[dict[str, object]]:
    """The models stored on the device (`gemstone_engine.inapp.models`)."""
    from gemstone_engine import inapp

    return inapp.models()


def prepare(model_id: str) -> bool:
    """Load `model_id` ahead of its first message (`gemstone_engine.inapp.prepare`)."""
    from gemstone_engine import inapp

    return inapp.prepare(model_id)


def release_memory() -> bool:
    """Unload the models unless one is answering (`gemstone_engine.inapp.release_memory`)."""
    from gemstone_engine import inapp

    return inapp.release_memory()


def offers() -> list[dict[str, object]]:
    """The models the app proposes for a download (`gemstone_engine.inapp.offers`)."""
    from gemstone_engine import inapp

    return inapp.offers()


def pull(model_id: str) -> str:
    """Download `model_id` into the app's model directory (`gemstone_engine.inapp.pull`); returns its Hugging Face id."""
    from gemstone_engine import inapp

    return inapp.pull(model_id)


def pull_plan(model_id: str) -> dict[str, object]:
    """The size of `model_id` and the free space, before a pull (`gemstone_engine.inapp.pull_plan`)."""
    from gemstone_engine import inapp

    return inapp.pull_plan(model_id)


def pull_steps(model_id: str) -> Iterator[dict[str, object]]:
    """`pull`, yielding its progress events (`gemstone_engine.inapp.pull_steps`)."""
    from gemstone_engine import inapp

    return inapp.pull_steps(model_id)


def delete(model_id: str) -> None:
    """Remove `model_id` from the app's model directory (`gemstone_engine.inapp.delete`)."""
    from gemstone_engine import inapp

    inapp.delete(model_id)


def chat(model_id: str, history: list[dict[str, object]], message: str) -> Iterator[str]:
    """The reply's WebSocket frames, ending with `<EOS>` (`gemstone_engine.inapp.chat`)."""
    from gemstone_engine import inapp

    return inapp.chat(model_id, history, message)


def load_check(path: str) -> str:
    """Import each native dependency, note whether the GIL stayed off, and write the report to `path`."""
    import importlib
    import sys

    lines = [f"python {sys.version.split()[0]} gil {sys._is_gil_enabled()}"]
    for name in ("tokenizers", "safetensors", "hf_xet", "psutil", "yaml", "torch", "transformers"):
        try:
            module = importlib.import_module(name)
            lines.append(f"OK {name} {getattr(module, '__version__', '')} gil {sys._is_gil_enabled()}")
        except BaseException as error:  # the report names every failure, whatever it is
            lines.append(f"FAIL {name} {type(error).__name__}: {error}")
    try:
        import torch

        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        lines.append(f"torch {torch.__version__} matmul {(x @ x.T).tolist()} gil {sys._is_gil_enabled()}")
    except BaseException as error:
        lines.append(f"FAIL torch op {type(error).__name__}: {error}")
    report = "\n".join(lines)
    with open(path, "w") as out:
        out.write(report + "\n")
    return report


def model_check(path: str, model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> str:
    """Download `model_id` into HF_HOME (the app's files directory, the one step the engine never does), then
    configure Gemstone's engine on that directory, list the models and chat through `gemstone_engine.inapp`.
    Each phase's seconds, the frames and the GIL state go to the report at `path`."""
    import os
    import sys
    import time

    lines: list[str] = []

    def note(text: str) -> None:
        lines.append(text)
        with open(path, "w") as out:
            out.write("\n".join(lines) + "\n")

    try:
        start = time.perf_counter()
        from huggingface_hub import snapshot_download

        snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        note(f"download {time.perf_counter() - start:.1f}s")

        start = time.perf_counter()
        configure(os.environ["HF_HOME"], device="cpu")
        listed = [entry.get("name") or entry.get("hf_id") for entry in models()]
        note(f"configure {time.perf_counter() - start:.1f}s models {listed}")

        start = time.perf_counter()
        frames = list(chat(model_id, [], "What is the capital of France?"))
        note(f"chat {time.perf_counter() - start:.1f}s frames {len(frames)} {''.join(frames)!r} "
             f"gil {sys._is_gil_enabled()}")
    except BaseException as error:
        import traceback

        note(f"FAIL {type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}")
    return "\n".join(lines)
