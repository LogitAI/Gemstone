"""
The Android app's Python payload (SPEC S3.1, #42): `api/src/main` minus the paths in
`app/src/androidMain/python-engine-excludes.txt`, shipped as the package `gemstone_engine`, next to the
app's own `gemstone_ondevice`. In a fresh interpreter where the server's packages (fastapi, starlette,
uvicorn, websockets) cannot be imported, `gemstone_ondevice` configures the engine with the app's model
directory and lists its models through `gemstone_engine.inapp`. No model, no network.
"""
import ast
import fnmatch
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDES = ROOT / "app" / "src" / "androidMain" / "python-engine-excludes.txt"
ONDEVICE = ROOT / "app" / "src" / "commonMain" / "python" / "src" / "main" / "gemstone_ondevice"


def excluded(relative: str, patterns) -> bool:
    return any(fnmatch.fnmatch(relative, p) or fnmatch.fnmatch(relative, p.rstrip("*").rstrip("/") + "/*")
               or relative == p.rstrip("/*") for p in patterns)


def payload(target: Path) -> Path:
    """Lay out what the app bundles: `gemstone_engine` (the filtered copy) and `gemstone_ondevice`."""
    patterns = [line.strip() for line in EXCLUDES.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    source = ROOT / "api" / "src" / "main"
    for path in source.rglob("*"):
        relative = path.relative_to(source).as_posix()
        if path.is_file() and not excluded(relative, patterns):
            out = target / "gemstone_engine" / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
    shutil.copytree(ONDEVICE, target / "gemstone_ondevice", ignore=shutil.ignore_patterns("__pycache__"))
    return target


def test_the_server_only_files_are_left_out(tmp_path):
    engine = payload(tmp_path) / "gemstone_engine"
    assert (engine / "inapp.py").is_file() and (engine / "engine.py").is_file()
    for name in ("server.py", "ollama_api.py", "openai_api.py", "leases.py", "static", "webpack"):
        assert not (engine / name).exists(), name


def test_ondevice_lists_the_app_models_without_the_server_packages(tmp_path):
    root = payload(tmp_path / "payload")
    models_dir = tmp_path / "models"
    (models_dir / "hub").mkdir(parents=True)
    script = textwrap.dedent(f"""
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("fastapi", "starlette", "uvicorn", "websockets", "api"):
                    raise ImportError("blocked: " + name)
        sys.meta_path.insert(0, Block())
        sys.path.insert(0, {str(root)!r})
        import gemstone_ondevice
        gemstone_ondevice.configure({str(models_dir)!r})
        print(repr(gemstone_ondevice.models()))
    """)
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def _parameters(path, function):
    tree = ast.parse(path.read_text())
    arguments = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function).args
    return {a.arg for a in arguments.args + arguments.kwonlyargs}


def test_the_app_can_set_every_option_of_the_engine():
    """`gemstone_ondevice.configure` names the options, for the type check; `engine_class` is for the engine's tests."""
    engine = _parameters(ROOT / "api" / "src" / "main" / "inapp.py", "configure") - {"engine_class"}
    assert _parameters(ONDEVICE / "__init__.py", "configure") == engine
