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
