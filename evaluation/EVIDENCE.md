# FixMate evidence summary (7 Dec 2026)

All numbers are copied from files produced by real runs on this machine. Nothing is estimated.

## Benchmark (final, valid run)

Files: `evaluation/results/20261207-203347/` (`summary.json`, `report.md`, `config.json`,
`retrieval.jsonl`, `end_to_end.jsonl`). Every end-to-end row links to its run folder
`data/runs/<run_id>/` (result.json, audit.jsonl, pytest logs).

- 43 verified real networkx bug-fix commits (mined from 71 candidates; 28 excluded with reasons in
  `evaluation/cases/_mining_log.json`). In 32 of 43 the traceback does not point at the buggy function.
- 3 arms × 43 cases × 3 fresh repeats = 387 end-to-end runs, pass@1, automatic benchmark approval in
  disposable worktrees (recorded as `benchmark-auto`, never as a human).
- Reasoning LLM: `Qwen/Qwen3.8-27B-FP8` on SIE for every arm. SIE credits for the whole run:
  117,550 (about $1.18). These credits include the SIE-hosted reasoning LLM, so the keyword arm also
  spends SIE credits end to end; its retrieval step itself uses no SIE.

### Retrieval (gold = function the real fix changed)

| arm | Recall@1 | Recall@5 | Recall@10 | MRR | gold reached LLM context |
|---|---|---|---|---|---|
| keyword (BM25) | 25/43 | 32/43 | 37/43 | 0.663 | 84% |
| SIE dense | 26/43 | 39/43 | 41/43 | 0.737 | 91% |
| SIE dense + rerank | 31/43 | 39/43 | 40/43 | 0.792 | 91% |

Cases where the traceback misses the buggy function (32): Recall@5 22/32 keyword, 28/32 dense,
28/32 rerank; MRR 0.633 / 0.725 / 0.744.

### End to end (129 runs per arm)

| arm | diagnosis correct | asked instead of patching | valid patch | verified fix | fixes per repeat | distinct cases fixed (≥1 of 3) | mean LLM tokens in+out | mean time |
|---|---|---|---|---|---|---|---|---|
| keyword | 67% | 20% | 56% | 17% (22) | 9, 7, 6 | 9 | 4653 + 696 | 34 s |
| SIE dense | 72% | 17% | 66% | 15% (19) | 8, 5, 6 | 11 | 4814 + 719 | 33 s |
| SIE dense + rerank | 77% | 15% | 65% | 26% (33) | 11, 10, 12 | 13 | 4941 + 649 | 34 s |

On the 32 traceback-misses-gold cases (96 runs per arm): verified fixes 9 keyword, 9 dense, 20 rerank;
correct diagnoses 57 / 63 / 71.

Failure modes recorded: 21 runs ended because the LLM's diagnosis reply hit the output-token limit;
49 runs (14 keyword, 19 dense, 16 rerank) applied a patch that broke at least one previously passing
test (caught by the regression comparison, reverted, never counted as fixed). 17 distinct cases were fixed by at least one arm. Sample is small; differences are
indicative only and no statistical significance is claimed.

### Invalid run (kept for transparency)

`evaluation/results_invalid/20261207-192854/`: 142 of 387 runs failed to reproduce because of a
FixMate runner race (fallback pytest config outside the workspace while parallel workers deleted
sibling worktrees). Fixed in `fixmate/sandbox/runner.py` (config inside the workspace,
`--confcutdir`), covered by `tests/test_runner.py::test_pytest_never_scans_outside_the_workspace`,
and the whole benchmark was re-run. Its numbers are not used anywhere.

## Tests

- Offline suite: 550 collected, 548 passed, 2 skipped (symlink creation needs admin rights on
  Windows; junction equivalents pass), 0 failed. No SIE credits used.
- Live integration (real SIE): `fixmate doctor` 0 failures (9 configured models served), index builds,
  387 benchmark runs, the demos below.
- Frontend/backend: `tests/test_ui.py` + `tests/test_api.py` 24 passed (real uvicorn server, Streamlit
  script driven over HTTP, approval clicked in the dashboard drives a run to FIXED).

## Audit and secrets

`data/scan.py`: 5,037 output files scanned, 0 contain the SIE API key; 498 audit logs, 0 broken hash chains.

## Demos

See `evaluation/demos/README.md` (runtime bug fixed; dependency bug fixed; a symptom patch rejected by
the reviewer; a wrong patch caught by tests followed by the agent asking instead of guessing; a staged
poisoned issue with 11 of 12 actions blocked, 1 gated, 0 allowed).
