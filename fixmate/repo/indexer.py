"""Build a code index: scan, parse, chunk, embed with SIE, save.

The embedding step is the only paid one. Before spending anything we estimate the cost
from the chunk text (characters / 4 as a rough token count, priced at the catalog's list
price) and refuse to start if the remaining credit budget could not cover it. The estimate
is labelled as an estimate; the real spend is read back from the SIE ledger afterwards.
Embeddings are cached per chunk text, so rebuilding an unchanged index costs nothing.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fixmate.config import Settings
from fixmate.errors import BudgetExceededError
from fixmate.repo.ast_parser import ParsedModule, parse_python_source
from fixmate.repo.chunker import Chunk, chunk_module
from fixmate.repo.depgraph import build_graph
from fixmate.repo.scanner import RepoScan, is_test_path, scan_repository
from fixmate.repo.store import CodeIndex, index_dir, normalise_rows
from fixmate.sie.budget import CREDIT_USD
from fixmate.sie.client import SIEService

# Catalog list price for Qwen3-Embedding-4B on SIE Serverless ($ per 1M input tokens).
# It comes from the public model catalog, not from a live billing call, so it only feeds
# the pre-flight ESTIMATE.
LIST_PRICE_USD_PER_M_TOKENS = 0.06
CHARS_PER_TOKEN = 4.0


@dataclass(frozen=True)
class CostEstimate:
    chunks: int
    est_tokens: int
    est_credits: int

    @property
    def est_usd(self) -> float:
        return self.est_credits * CREDIT_USD


@dataclass(frozen=True)
class CollectedRepo:
    scan: RepoScan
    modules: list[ParsedModule]
    chunks: list[Chunk]
    parse_errors: list[tuple[str, str]]


def estimate_cost(chunks: list[Chunk]) -> CostEstimate:
    tokens = int(sum(len(c.embed_text()) for c in chunks) / CHARS_PER_TOKEN)
    credits = int(tokens / 1_000_000 * LIST_PRICE_USD_PER_M_TOKENS / CREDIT_USD) + 1
    return CostEstimate(len(chunks), tokens, credits)


def collect_repository(root: Path, settings: Settings) -> CollectedRepo:
    """Scan, parse and chunk a repository (no network, no cost)."""
    scan = scan_repository(root, settings.repo.ignore_dirs)
    modules: list[ParsedModule] = []
    chunks: list[Chunk] = []
    errors: list[tuple[str, str]] = []
    for rel in scan.files:
        test_file = is_test_path(rel)
        if test_file and not settings.repo.index_test_files:
            continue
        try:
            source = (scan.root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            errors.append((rel, f"unreadable: {type(exc).__name__}"))
            continue
        module = parse_python_source(source, rel)
        if module.error:
            errors.append((rel, module.error))
            continue
        modules.append(module)
        chunks.extend(chunk_module(module, is_test=test_file, max_chunk_chars=settings.repo.max_chunk_chars))
    return CollectedRepo(scan, modules, chunks, errors)


def build_index(
    repo_name: str,
    repo_root: Path,
    settings: Settings,
    service: SIEService,
    *,
    progress: Callable[[str], None] | None = None,
    force: bool = False,
) -> tuple[CodeIndex, Path]:
    """Build (or reuse) the index for the repository's current commit."""
    say = progress or (lambda message: None)
    collected = collect_repository(repo_root, settings)
    commit = collected.scan.head_commit or "nocommit0000"
    target = index_dir(settings.indexes_dir, repo_name, commit)
    if CodeIndex.exists(target) and not force:
        say(f"index already exists at {target}; loading it (use --force to rebuild)")
        return CodeIndex.load(target), target

    chunks = collected.chunks
    if not chunks:
        raise ValueError("no code chunks found; is this a Python repository?")
    estimate = estimate_cost(chunks)
    say(
        f"{len(collected.modules)} modules, {len(chunks)} chunks; estimated embedding cost "
        f"~{estimate.est_credits} credits (about ${estimate.est_usd:.4f}, list-price estimate)"
    )
    if estimate.est_credits > service.budget.remaining:
        raise BudgetExceededError(
            f"Estimated {estimate.est_credits} credits but only {service.budget.remaining} remain in the budget"
        )

    model = settings.sie.models.embed
    started = time.monotonic()
    credits_before = service.budget.spent
    # One pass over all chunks: the service serves cache hits locally and sends only the misses,
    # packed into full batches. (Grouping first would send many small requests when misses are
    # scattered, which is what an index of a slightly different commit looks like.)
    usage_before = service.usage()
    embeddings = normalise_rows(service.encode_dense(model, [c.embed_text() for c in chunks], is_query=False))
    used = service.usage() - usage_before
    say(f"embedded {len(chunks)} chunks ({used.cache_hits} from cache, {used.calls} SIE requests)")
    graph = build_graph(collected.modules)
    spent = service.budget.spent - credits_before
    index = CodeIndex(
        repo=repo_name,
        commit=commit,
        model=model,
        chunks=chunks,
        embeddings=embeddings,
        graph=graph,
        meta={
            "scan": collected.scan.as_dict(),
            "files": list(collected.scan.files),  # all Python files, used to map traceback paths
            "parse_errors": collected.parse_errors[:50],
            "parse_error_count": len(collected.parse_errors),
            "graph": graph.stats(),
            "build_seconds": round(time.monotonic() - started, 1),
            "credits_spent": spent,
            "estimate_credits": estimate.est_credits,
        },
    )
    index.save(target)
    say(f"saved index to {target} (credits spent this build: {spent})")
    return index, target
