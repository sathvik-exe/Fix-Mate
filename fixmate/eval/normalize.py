"""Make captured test output identical across runs.

The benchmark gives every retrieval arm the SAME failure text. Raw pytest output contains
timings and absolute workspace paths that differ run to run (and would defeat the LLM cache
and add noise), so those are replaced by stable placeholders. Nothing semantic is removed:
node ids, frames, code lines, assertion messages and exception types are preserved.
"""

from __future__ import annotations

import re
from pathlib import Path

_TIMING = re.compile(r"\bin \d+(?:\.\d+)?s\b(?: \(\d+:\d+:\d+\))?")
_PAREN_TIMING = re.compile(r"\(\d+(?:\.\d+)?s\)")
_TEMP_RUN = re.compile(r"[A-Za-z]:[\\/][^\s\"']*?test-runs[\\/][^\s\"']*")


def normalise_failure_text(text: str, workspace: Path | None = None) -> str:
    cleaned = text.replace("\r\n", "\n")
    if workspace is not None:
        for variant in {str(workspace), str(workspace).replace("\\", "/"), str(workspace.resolve()),
                        str(workspace.resolve()).replace("\\", "/")}:
            cleaned = cleaned.replace(variant + "\\", "").replace(variant + "/", "").replace(variant, "<repo>")
    cleaned = _TEMP_RUN.sub("<tmp>", cleaned)
    cleaned = _TIMING.sub("in Xs", cleaned)
    cleaned = _PAREN_TIMING.sub("(Xs)", cleaned)
    return cleaned.strip() + "\n"
