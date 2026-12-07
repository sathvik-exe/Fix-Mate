"""Parse Python source with the standard ``ast`` module.

For each file we extract:
  * top-level functions and classes, and the methods of those classes (nested functions
    stay inside their parent's source, because they cannot be called from elsewhere),
  * the import statements (kept raw; ``depgraph`` resolves them against the repository),
  * the simple names each function calls (``foo()`` -> ``foo``, ``obj.bar()`` -> ``bar``),
    a static, approximate call graph input.

Files that fail to parse are reported with the error instead of aborting the scan.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import PurePosixPath


@dataclass(frozen=True)
class Symbol:
    kind: str  # function | method | class
    qualname: str  # e.g. "Graph.add_edge"
    name: str
    start_line: int  # 1-based, includes decorators
    end_line: int
    signature: str
    docstring: str
    parent: str | None = None
    calls: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ImportRef:
    module: str  # "" for `from . import x`
    names: tuple[str, ...]  # imported names; () for a plain `import a.b`
    level: int  # leading dots of a relative import
    alias: str | None = None


@dataclass
class ParsedModule:
    path: str  # repo-relative posix path
    module_name: str
    lines: list[str]
    docstring: str
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[ImportRef] = field(default_factory=list)
    error: str | None = None


def module_name_for(rel_path: str) -> str:
    """``networkx/algorithms/flow.py`` -> ``networkx.algorithms.flow``; ``pkg/__init__.py`` -> ``pkg``."""
    parts = list(PurePosixPath(rel_path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _called_names(node: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return frozenset(names)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    try:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            return f"class {node.name}({bases})" if bases else f"class {node.name}"
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"
    except Exception:  # unparse can fail on exotic syntax; the name alone is still useful
        return node.name


def _start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    decorators = [d.lineno for d in node.decorator_list]
    return min([node.lineno, *decorators])


def _function_symbol(
    node: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str, kind: str, parent: str | None
) -> Symbol:
    return Symbol(
        kind=kind,
        qualname=qualname,
        name=node.name,
        start_line=_start_line(node),
        end_line=node.end_lineno or node.lineno,
        signature=_signature(node),
        docstring=(ast.get_docstring(node) or "").strip(),
        parent=parent,
        calls=_called_names(node),
    )


def parse_python_source(source: str, rel_path: str) -> ParsedModule:
    """Parse ``source``. Never raises for bad Python; the error is stored on the result."""
    lines = source.splitlines()
    module = ParsedModule(path=rel_path, module_name=module_name_for(rel_path), lines=lines, docstring="")
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        module.error = f"{type(exc).__name__}: {exc}"[:200]
        return module

    module.docstring = (ast.get_docstring(tree) or "").strip()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                module.imports.append(ImportRef(alias.name, (), 0, alias.asname))
        elif isinstance(node, ast.ImportFrom):
            module.imports.append(
                ImportRef(node.module or "", tuple(a.name for a in node.names), node.level or 0)
            )
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            module.symbols.append(_function_symbol(node, node.name, "function", None))
        elif isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)]
            module.symbols.append(
                Symbol(
                    kind="class",
                    qualname=node.name,
                    name=node.name,
                    start_line=_start_line(node),
                    end_line=node.end_lineno or node.lineno,
                    signature=_signature(node),
                    docstring=(ast.get_docstring(node) or "").strip(),
                    calls=frozenset().union(*(_called_names(m) for m in methods)) if methods else frozenset(),
                )
            )
            for method in methods:
                module.symbols.append(_function_symbol(method, f"{node.name}.{method.name}", "method", node.name))
    return module
