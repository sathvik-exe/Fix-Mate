"""Evaluation case records.

A case is a REAL bug-fix commit from the repository's history that was verified on this
machine: the commit's tests fail on the parent commit and pass on the fix commit, the failure
reproduces twice, and the fix changes at least one function body. Cases live in
``evaluation/cases/*.json`` (tracked in git) so results can be reproduced.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fixmate.eval.gold import GoldSymbol


@dataclass
class EvalCase:
    id: str
    repo: str
    fix_commit: str
    parent_commit: str
    date: str
    subject: str
    source_files: list[str]
    test_files: list[str]
    failing_tests: list[str]  # fail on the parent (with the fix commit's tests), pass on the fix commit
    gold_patch: str
    gold_symbols: list[GoldSymbol]
    failure_text: str  # normalised pytest output of the failing tests on the parent commit
    traceback_mentions_gold: bool  # does any traceback frame fall inside a gold function?
    verification: dict[str, Any] = field(default_factory=dict)

    def gold_keys(self) -> set[str]:
        return {g.key() for g in self.gold_symbols}

    def gold_files(self) -> set[str]:
        return {g.path for g in self.gold_symbols}

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["gold_symbols"] = [asdict(g) for g in self.gold_symbols]
        return data

    @staticmethod
    def from_json(data: dict[str, Any]) -> EvalCase:
        data = dict(data)
        data["gold_symbols"] = [GoldSymbol(**g) for g in data["gold_symbols"]]
        return EvalCase(**data)


def save_case(directory: Path, case: EvalCase) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case.id}.json"
    path.write_text(json.dumps(case.to_json(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_cases(directory: Path) -> list[EvalCase]:
    """Load every case file. Files starting with '_' (logs, indexes) are not cases."""
    return [
        EvalCase.from_json(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(Path(directory).glob("*.json"))
        if not p.name.startswith("_")
    ]
