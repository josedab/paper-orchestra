import ast
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("methods", "utils", "autoraters", "frontend")
LEGACY_MODULES = ("utils.gemini_utils", "utils.openai_utils", "utils.llm_backend_utils")
SDK_OWNERS = {
    "google.genai": "utils/llm/_gemini.py",
    "openai": "utils/llm/_openai.py",
    "copilot": "utils/llm/_copilot.py",
}
OPTIONAL_SDKS = {"copilot"}


class Import(NamedTuple):
    path: str
    line: int
    statement: str
    modules: tuple[str, ...]
    in_function: bool


def production_files() -> list[Path]:
    files = sorted(ROOT.glob("*.py"))
    for package in PACKAGES:
        files += sorted((ROOT / package).rglob("*.py"))
    return files


def _imports(path: Path) -> list[Import]:
    relative = path.relative_to(ROOT)
    package = relative.parent.parts
    found = []

    def visit(node, in_function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                modules = tuple(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = child.module or ""
                if child.level:
                    parent = package[: len(package) - child.level + 1]
                    base = ".".join(
                        [*parent, *([child.module] if child.module else [])]
                    )
                modules = (base, *(f"{base}.{alias.name}" for alias in child.names))
            else:
                visit(
                    child,
                    in_function
                    or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)),
                )
                continue
            found.append(
                Import(
                    relative.as_posix(),
                    child.lineno,
                    ast.unparse(child),
                    modules,
                    in_function,
                )
            )

    visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(relative)), False)
    return found


IMPORTS = [found for path in production_files() for found in _imports(path)]


def _imports_module(found: Import, module: str) -> bool:
    return any(
        name == module or name.startswith(module + ".") for name in found.modules
    )


@pytest.mark.parametrize("sdk", sorted(SDK_OWNERS))
def test_only_the_owning_provider_imports_an_sdk(sdk):
    owner = SDK_OWNERS[sdk]
    optional = sdk in OPTIONAL_SDKS
    offenders = [
        f"{found.path}:{found.line}: {found.statement}"
        for found in IMPORTS
        if _imports_module(found, sdk)
        and not (found.path == owner and (found.in_function or not optional))
    ]
    rule = (
        f"{sdk} is optional, so only function bodies in {owner} may import it"
        if optional
        else f"Only {owner} may import {sdk}"
    )
    assert not offenders, f"{rule}:\n" + "\n".join(offenders)


def test_legacy_llm_modules_are_deleted():
    present = [
        module
        for module in LEGACY_MODULES
        if (ROOT / (module.replace(".", "/") + ".py")).exists()
    ]
    assert not present, f"Legacy LLM modules still exist: {present}"


def test_nothing_imports_the_legacy_llm_modules():
    offenders = [
        f"{found.path}:{found.line}: {found.statement}"
        for found in IMPORTS
        if any(_imports_module(found, module) for module in LEGACY_MODULES)
    ]
    assert not offenders, "Imports of deleted legacy LLM modules:\n" + "\n".join(
        offenders
    )
