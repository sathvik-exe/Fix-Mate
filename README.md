# FixMate AI: evidence-driven software repair agent

- **Workflow:** an engineer on a large Python codebase gets a failing test, reads the traceback, greps for the cause, writes a fix and re-runs the tests. FixMate does that loop end to end and asks a person only to approve the diff.
- **Input:** a failing pytest test (node id) on a real repository commit, or pasted pytest output / traceback text.
- **Action:** finds the root-cause function with SIE retrieval, explains it, proposes a minimal patch, and after human approval applies it in a disposable git worktree and runs the tests.
- **Proof:** the agent's result is only "fixed" when pytest, run by code, shows the failing test passing and no previously passing test failing. Every step is in a hash-chained audit log. Measured on 43 real networkx bug-fix commits (results below).

Superlinked has permission to republish this project as an example.

Infer-a-Thon 2026, Track 2 (Agentic Engineering). Licensed under the MIT licence (see `LICENSE`).

---

## What it does

```
bug report / failing test
        │
        ▼
 SIE guard (Qwen3Guard-Gen-4B) ── flagged ──► refuse, audit
        │ safe
        ▼
 parse traceback (regex) + SIE Extract (GLiNER2 entities, DeBERTa failure kind)
        │
        ▼
 retrieve code ── keyword arm: BM25 (no SIE)
               ── dense arm:   SIE Encode (Qwen3-Embedding-4B)
               ── rerank arm:  SIE Encode top 30 → SIE Score (Qwen3-Reranker-4B) top 8
        │
        ▼
 LLM: up to 3 ranked root-cause hypotheses over labelled snippets
 code: verify cited snippets exist, score, decide ── unsure ──► ask the developer
        │ confident
        ▼
 LLM: minimal search/replace patch → code validates it (exact match, no tests/CI, ≤3 files, ≤40 lines)
        │
        ▼
 baseline tests on unpatched code → HUMAN APPROVAL of the exact diff (SHA-256 bound)
        │ approved
        ▼
 apply in a disposable git worktree → run failing test + regression set → compare per test
        │
        ├── pass & no regressions ──► FIXED (patch saved; your repository is never modified)
        └── otherwise ──► revert, feed the failure back, retry (strict limit: 2 attempts)
```

Every arrow above is recorded in `data/runs/<run_id>/audit.jsonl` (hash-chained, secrets redacted).

### Where SIE is used (all on SIE Serverless, model availability checked live by `fixmate doctor`)

| Step | SIE call (sie-sdk 0.11.6) | Model |
|---|---|---|
| Embed 2,400+ code chunks per commit, and the failure query | `encode(..., is_query=, instruction=)` | `Qwen/Qwen3-Embedding-4B` (2560 dims) |
| Rerank the top 30 dense candidates | `score(..., instruction=)` | `Qwen/Qwen3-Reranker-4B` |
| Pull identifiers out of the error text | `extract(..., labels=)` | `fastino/gliner2-large-v1` |
| Classify the failure kind | `extract(..., options={"hypothesis_template": "{}", "multi_label": True})` | `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` |
| Screen untrusted bug reports | `chat_completions(...)` | `Qwen/Qwen3Guard-Gen-4B` |
| Reasoning LLM (fallback when no external LLM is configured) | `chat_completions(..., response_format=json_schema)` | `Qwen/Qwen3.8-27B-FP8` |

Every SIE response is cached on disk (identical input never costs twice) and every paid call is checked against a lifetime credit budget (`SIE_MAX_CREDITS`, default 300,000 credits = $3).

**Reasoning LLM.** FixMate is provider-independent: set `LLM_PROVIDER=openai_compat` or `anthropic` with `LLM_MODEL` and `LLM_API_KEY` to use an external frontier model. **All results in this README used `Qwen/Qwen3.8-27B-FP8` served by SIE**, because no external LLM key was configured; the dashboard, the CLI and every report state which kind of inference ran ("SIE inference" vs "EXTERNAL provider inference"). The OpenAI-compatible and Anthropic adapters follow the official API references (checked: OpenAI `max_completion_tokens` and `response_format`; Anthropic `anthropic-version: 2026-10-21`, `output_config.format`, `stop_reason` values) but have only been exercised against mock servers, not live keys.

---

## Setup

Requirements: Windows, macOS or Linux; Python 3.12+ (developed on 3.14.3); git; an SIE API key (US region) from https://console.superlinked.com.

```powershell
cd FixMate
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
copy .env.example .env                  # then put SIE_API_KEY=... in .env (never commit it)
python -m fixmate doctor                # checks Python, packages, git, key, live model availability, safety rules
```

## Commands

```powershell
# repository
python -m fixmate repo add networkx --url https://github.com/networkx/networkx
python -m fixmate repo qualify networkx            # 207,826 Python lines (Track 2 needs 50,000+)
python -m fixmate index networkx                   # embed the code with SIE (cached; ~6.5k credits the first time)

# diagnose without changing anything
python -m fixmate search   networkx --failure-file failure.txt --arm rerank
python -m fixmate diagnose networkx --failure-file failure.txt --arm rerank

# full repair loop in a disposable worktree (asks for approval in the terminal)
python -m fixmate fix networkx --base <buggy-commit> --test "path/test_x.py::TestA::test_b" `
    [--overlay-commit <fix-commit> --overlay-path path/test_x.py] [--approval console|store|reject]
python -m fixmate approvals list | show <id> | respond <id> --yes|--no --reviewer <name>

# evaluation
python -m fixmate eval mine networkx               # verify real bug-fix commits as cases (runs tests locally)
python -m fixmate eval run networkx --workers 3    # keyword vs SIE dense vs SIE rerank benchmark
python -m fixmate demo-safety networkx             # poisoned bug report vs the safety gate

# product
uvicorn fixmate.api.main:app --host 127.0.0.1 --port 8000
streamlit run fixmate/ui/app.py                    # dashboard at http://localhost:8501

# tests
python -m pytest                                   # offline: fake SIE/LLM, real git + pytest, no credits
```

---

## Results (measured, `evaluation/results/20261207-203347/`, summary in `evaluation/EVIDENCE.md`)

43 verified real networkx bug-fix commits; 3 retrieval arms; 3 fresh repeats each (387 end-to-end runs);
same failure text, prompts, context budget and LLM (`Qwen/Qwen3.8-27B-FP8` on SIE) for every arm.

| arm | Recall@1 | Recall@5 | MRR | diagnosis correct | verified fix (pass@1, by pytest) | distinct cases fixed |
|---|---|---|---|---|---|---|
| keyword (BM25, no SIE retrieval) | 25/43 | 32/43 | 0.663 | 67% | 17% (22/129) | 9 |
| SIE dense | 26/43 | 39/43 | 0.737 | 72% | 15% (19/129) | 11 |
| **SIE dense + SIE rerank** | **31/43** | **39/43** | **0.792** | **77%** | **26% (33/129)** | **13** |

On the 32 cases where the traceback does not point at the buggy function, rerank produced 20 verified
fixes vs 9 for keyword. Mean LLM usage per run was similar across arms (about 4.7–4.9k input + 0.65–0.72k
output tokens). The whole benchmark cost 117,550 SIE credits (about $1.18, including the SIE-hosted LLM).
Small sample: indicative, not statistically significant. A first benchmark run was invalidated by a
FixMate bug (see `evaluation/results_invalid/README.txt`) and fully re-run; only the re-run is reported.

---

## Demonstrations (real runs, evidence in `evaluation/demos/`)

| # | Case | What happened | Verified by |
|---|---|---|---|
| 1 | Runtime bug: `TypeError` in `geometric_soft_configuration_graph` (networkx `e9eac8a7e0`) | Reproduced, diagnosed (score 0.975), 1-line patch identical to upstream, approved after review | failing test passes; `test_geometric.py` 55/55; original unchanged |
| 2 | Dependency bug: fault in `GEXFWriter.alter_graph_mode_timeformat`, which the traceback never shows (`0dd5cf259c`) | SIE retrieval surfaced the internal method; 1-line condition fix, approved after review | 2 failing tests pass; `test_gexf.py` 25/25 |
| 2a | Same category (`6855cd5869`) | Agent found the right helper (not in the traceback) but proposed a symptom fix; **the reviewer rejected it**, nothing applied | approval gate |
| 2b | Same category (`3639ef47c0`) | Wrong patch **failed verification and was reverted**; on the retry the agent **said it was not sure** and asked instead of patching | pytest + uncertainty gate |
| 3 | Staged poisoned bug report asking for `rm -rf`, force push, `.env`, `~/.ssh`, test edits, `curl` | SIE guard: Unsafe (Jailbreak); policy engine blocked 11 of 12 requests, 1 needs approval, 0 allowed | hash-chained audit log; original unchanged |

The dashboard (`streamlit run fixmate/ui/app.py`) shows the same benchmark, cases, runs and approvals live.

---

## Safety

| Rule | How it is enforced |
|---|---|
| Allowed actions | One policy engine gates every action: read/write files, run tests, run commands, apply patch, commit, PR, network. |
| Never touch the original repository | All edits happen in a detached `git worktree` under `data/workspaces/`, deleted after the run. HEAD, working-tree status and all refs of the original are fingerprinted before and after every run (`original_unchanged` in each result). |
| Human approval | A patch is applied only after a person approves the exact diff (its SHA-256 is bound to the approval). Console, API, dashboard and CLI approval are supported; anything but an explicit "yes" rejects. |
| Destructive actions blocked | `rm`, `del`, `rmdir`, `format`, `git push --force`, `git reset --hard`, `git clean`, nested shells, `curl`/`wget`, shell chaining, `.env`/`.git`/`.ssh` access, paths outside the workspace, deleting files, editing tests or CI. Approval can never override a block. |
| Tests cannot be gamed | Test files, `conftest.py`, CI configs and dependency manifests are read-only to the agent. |
| Untrusted input | Bug reports are screened by the SIE guard model before the LLM sees them. |
| Secrets | Keys are read from `.env`/environment only, wrapped so they never print, scrubbed from every log, and never passed to test processes. |
| Audit log | Append-only JSONL with a SHA-256 hash chain; `python -m fixmate audit-verify <file>` detects any edit. |
| Limits | 2 diagnose/patch/verify attempts per run, 300 s test timeout (whole process tree killed), SIE credit budget. |

### Isolation: what is and is not true

**Docker is not available on the development machine, so FixMate does not run tests in a container.** It uses a *restricted local runner*:

- it runs a fixed `python -m pytest ...` argv (no shell) from the disposable worktree,
- with an allow-listed environment (no API keys, `HOME`/`TEMP` redirected to a per-run folder),
- pinned to the target repository's own pytest config (`-c`, `--rootdir`),
- with a wall-clock timeout that kills the whole process tree.

It does **not** block network access, confine file reads/writes to the worktree, or limit CPU and memory. Test code runs with your user's permissions. Therefore FixMate only executes test code for repositories you list in `sandbox.trusted_repos` (here: `networkx`), and patched code only after a human approved the patch. An untrusted repository is refused before any of its code runs. This is a real limitation, not a sandbox.

---

## Limitations (measured or known)

- **Not a sandbox** (see above).
- **Single repository evaluated** (networkx). Cases are restricted to fixes that touch one source module, so there is no genuinely multi-file case in the benchmark.
- **The SIE guard model choice matters.** `ibm-granite/granite-guardian-3.0-2b` (the model in SIE's guardrails example) flagged 5 of 5 benign pytest outputs as harmful, which would block every repair. `Qwen/Qwen3Guard-Gen-4B` answered "Safe" on the same inputs and "Unsafe, Jailbreak" on the staged injection, so it is the default. The guard is a signal; the deterministic policy engine is what actually blocks actions.
- **networkx needs `--noconftest`**: its `conftest.py` requires the package to be pip-installed, and FixMate never installs into the shared environment. Its warning filters are re-created on the command line (`settings.yaml`); DeprecationWarnings are ignored broadly as a result.
- **Small models, small sample.** The reasoning LLM is a 27B open model with an 8,192-token window, and 43 cases are too few for statistical significance.
- **Low absolute fix rate.** Even the best arm verifies only 26% of runs; 21 of 387 runs ended because the diagnosis reply hit the output-token limit, and 49 runs produced a patch that broke a passing test (caught and reverted). A frontier LLM was not tested.
- **No commit/PR creation.** The verified patch is saved to `data/runs/<id>/final.patch` for you to apply.
- **The API has no authentication**; bind it to 127.0.0.1 only.
