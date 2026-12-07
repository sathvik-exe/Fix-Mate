"""Static dependency graph for a repository snapshot.

Two layers, both derived from ``ast`` only (no execution):

  * **Import graph.** ``module -> set of repository modules it imports``. Absolute and
    relative imports are resolved against the modules that exist in the repository;
    anything else (stdlib, third-party) is ignored.
  * **Call edges.** For every function/method, the callee symbols we can resolve by name:
    first within the same module, then through names imported ``from x import y``, then a
    repository-wide name that is unique. Ambiguous names are left unresolved on purpose,
    so the graph is an under-approximation. It is a retrieval aid, not a type checker.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from fixmate.repo.ast_parser import ImportRef, ParsedModule


@dataclass(frozen=True)
class SymbolRef:
    path: str
    qualname: str

    def key(self) -> str:
        return f"{self.path}::{self.qualname}"


@dataclass
class DependencyGraph:
    imports: dict[str, set[str]] = field(default_factory=dict)  # module -> modules it imports
    imported_by: dict[str, set[str]] = field(default_factory=dict)
    callees: dict[str, set[str]] = field(default_factory=dict)  # "path::qualname" -> callee keys
    callers: dict[str, set[str]] = field(default_factory=dict)

    def callees_of(self, key: str) -> list[str]:
        return sorted(self.callees.get(key, ()))

    def callers_of(self, key: str) -> list[str]:
        return sorted(self.callers.get(key, ()))

    def imports_of(self, module: str) -> list[str]:
        return sorted(self.imports.get(module, ()))

    def stats(self) -> dict[str, int]:
        return {
            "modules": len(self.imports),
            "import_edges": sum(len(v) for v in self.imports.values()),
            "functions_with_callees": sum(1 for v in self.callees.values() if v),
            "call_edges": sum(len(v) for v in self.callees.values()),
        }


def _resolve_import(ref: ImportRef, importer: ParsedModule, known: set[str], is_package: bool) -> list[tuple[str, str | None]]:
    """Resolve one import to ``(module, imported_name_or_None)`` pairs that exist in the repo."""
    base: list[str]
    if ref.level:
        package_parts = importer.module_name.split(".") if importer.module_name else []
        if not is_package:
            package_parts = package_parts[:-1]
        drop = ref.level - 1
        if drop > len(package_parts):
            return []
        base = package_parts[: len(package_parts) - drop] if drop else package_parts
        if ref.module:
            base = base + ref.module.split(".")
    else:
        base = ref.module.split(".") if ref.module else []

    resolved: list[tuple[str, str | None]] = []
    if not ref.names:  # `import a.b.c`: depend on the longest existing prefix
        for end in range(len(base), 0, -1):
            candidate = ".".join(base[:end])
            if candidate in known:
                resolved.append((candidate, None))
                break
        return resolved
    module_name = ".".join(base)
    for name in ref.names:
        submodule = f"{module_name}.{name}" if module_name else name
        if submodule in known:
            resolved.append((submodule, None))  # `from pkg import submodule`
        elif module_name in known:
            resolved.append((module_name, name))  # `from module import name`
    return resolved


def build_graph(modules: list[ParsedModule]) -> DependencyGraph:
    graph = DependencyGraph()
    by_name = {m.module_name: m for m in modules if m.module_name}
    known = set(by_name)
    package_modules = {m.module_name for m in modules if m.path.endswith("__init__.py")}

    # Name -> definitions across the repository, for unique-name resolution.
    definitions: dict[str, list[SymbolRef]] = defaultdict(list)
    local_defs: dict[str, dict[str, SymbolRef]] = {}
    for module in modules:
        local: dict[str, SymbolRef] = {}
        for symbol in module.symbols:
            ref = SymbolRef(module.path, symbol.qualname)
            if symbol.kind in ("function", "class"):
                local[symbol.name] = ref
                definitions[symbol.name].append(ref)
        local_defs[module.module_name] = local

    imported_names: dict[str, dict[str, str]] = {}  # module -> local name -> source module
    for module in modules:
        graph.imports.setdefault(module.module_name, set())
        names: dict[str, str] = {}
        for ref in module.imports:
            for target, imported in _resolve_import(ref, module, known, module.module_name in package_modules):
                if target != module.module_name:
                    graph.imports[module.module_name].add(target)
                    graph.imported_by.setdefault(target, set()).add(module.module_name)
                if imported:
                    names[imported] = target
        imported_names[module.module_name] = names

    for module in modules:
        mine = local_defs.get(module.module_name, {})
        via_import = imported_names.get(module.module_name, {})
        qualnames = {s.qualname for s in module.symbols}
        for symbol in module.symbols:
            if symbol.kind == "class":
                continue
            caller = SymbolRef(module.path, symbol.qualname).key()
            targets: set[str] = set()
            for name in symbol.calls:
                target: SymbolRef | None = None
                if symbol.parent and f"{symbol.parent}.{name}" in qualnames:
                    target = SymbolRef(module.path, f"{symbol.parent}.{name}")  # self.helper() in the same class
                if target is None:
                    target = mine.get(name)
                if target is None and name in via_import:
                    target = local_defs.get(via_import[name], {}).get(name)
                if target is None and len(definitions.get(name, ())) == 1:
                    target = definitions[name][0]
                if target is not None and target.key() != caller:
                    targets.add(target.key())
            graph.callees[caller] = targets
            for callee in targets:
                graph.callers.setdefault(callee, set()).add(caller)
    return graph
