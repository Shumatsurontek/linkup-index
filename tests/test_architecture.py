"""The architecture, as a test: three layers above `config`, and imports only flow downward.

    config        Paths, bounds, the arms, the decision rule
    engine        what answers a query and what builds what it reads
    benchmarks    reads the engine, writes eval/results/
    surfaces      how people and agents reach it: HTTP API and UI, MCP tools, CLI

A benchmark may launch a surface (the agent benchmark starts the MCP server), but only as a
command line, never by import. The engine knows nothing of HTTP, MCP or how it is scored.
"""

import ast
from pathlib import Path

from newsearch import config

PACKAGE = Path(config.__file__).parent
LAYERS = {"config": 0, "engine": 1, "benchmarks": 2, "surfaces": 3}
FRAMEWORKS = {"fastapi", "uvicorn", "starlette", "mcp"}  # what only a surface may import


def layer(module: str) -> str:
    """`newsearch.engine.index` -> engine; `newsearch.config` -> config."""
    parts = module.split(".")
    assert parts[0] == "newsearch" and len(parts) > 1, module
    return "config" if parts[1] == "config" else parts[1]


def imports(path: Path) -> list[tuple[int, str]]:
    """Every module imported by `path`, at any depth (cli.py imports inside its commands)."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            # `from newsearch.engine import index` names modules; `from newsearch.config import Paths` names objects.
            package = node.module
            found += [(node.lineno, f"{package}.{alias.name}" if package in ("newsearch", "newsearch.engine", "newsearch.benchmarks", "newsearch.surfaces") else package) for alias in node.names]
    return found


def modules() -> list[Path]:
    found = [path for path in PACKAGE.rglob("*.py") if path.name != "__init__.py"]
    assert {layer("newsearch." + ".".join(path.relative_to(PACKAGE).with_suffix("").parts)) for path in found} == set(LAYERS), "a module sits outside the layers"
    return found


def test_imports_only_flow_down_the_layers():
    upward = []
    for path in modules():
        own = layer("newsearch." + ".".join(path.relative_to(PACKAGE).with_suffix("").parts))
        for line, module in imports(path):
            if module.startswith("newsearch.") and LAYERS[layer(module)] > LAYERS[own]:
                upward.append(f"{path.relative_to(PACKAGE)}:{line} ({own}) imports {module} ({layer(module)})")
    assert upward == []


def test_only_a_surface_knows_about_http_or_mcp():
    leaks = [f"{path.relative_to(PACKAGE)}:{line} imports {module}" for path in modules() if path.relative_to(PACKAGE).parts[0] != "surfaces"
             for line, module in imports(path) if module.split(".")[0] in FRAMEWORKS]
    assert leaks == []
