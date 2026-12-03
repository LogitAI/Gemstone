"""Gemstone's on-device Python (#42). For now only the load check of the engine's native dependencies."""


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
    """Download `model_id` into HF_HOME (the app's files directory), load it with transformers on torch and
    generate a few greedy tokens. Each phase's seconds and the GIL state go to the report at `path`."""
    import sys
    import time

    lines = []

    def note(text):
        lines.append(text)
        with open(path, "w") as out:
            out.write("\n".join(lines) + "\n")

    try:
        start = time.perf_counter()
        from huggingface_hub import snapshot_download

        local = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        note(f"download {time.perf_counter() - start:.1f}s {local}")

        start = time.perf_counter()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(local)
        model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.float32).eval()
        note(f"load {time.perf_counter() - start:.1f}s params {sum(p.numel() for p in model.parameters())}")

        start = time.perf_counter()
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
                                               tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=12, do_sample=False)
        text = tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        note(f"generate {time.perf_counter() - start:.1f}s {text!r} gil {sys._is_gil_enabled()}")
    except BaseException as error:
        import traceback

        note(f"FAIL {type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}")
    return "\n".join(lines)
