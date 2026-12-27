"""
Serving does not know the harness (SPEC S1.6): what loads, stores and runs a model, and the public routes,
reach nothing of `harness/`, directly or through another module. So they serve an outside harness, or
another program, as they serve Gemstone's own chat.
"""
import ast
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1] / "src" / "main"
CHAT = {"server", "inapp"}  # the two doors of Gemstone's own chat


def modules():
    out = {}
    for path in MAIN.rglob("*.py"):
        parts = path.relative_to(MAIN).with_suffix("").parts
        if parts[0] not in ("static", "webpack"):
            out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return out


def imported(name, path):
    """ The modules of Gemstone that a file imports, inside its functions too. """
    package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[:len(package) - node.level + 1] + (node.module.split(".") if node.module else [])
            yield ".".join(base)
            yield from (".".join([*base, alias.name]) for alias in node.names)


def test_serving_reaches_nothing_of_the_harness():
    known = modules()
    graph = {name: {i for i in imported(name, path) if i in known} for name, path in known.items()}
    assert "harness" in graph["server"] and "harness" in graph["inapp"] and "engine" in graph["registry"]
    for start in sorted(known):
        if start in CHAT or start.split(".")[0] == "harness":
            continue
        reached, waiting = set(), [start]
        while waiting:
            for one in graph[waiting.pop()] - reached:
                reached.add(one)
                waiting.append(one)
        wrong = {one for one in reached if one.split(".")[0] in {"harness", *CHAT}}
        assert not wrong, f"{start} reaches {sorted(wrong)}"
