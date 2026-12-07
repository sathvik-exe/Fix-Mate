# FixMate benchmark report

- Cases: 2 verified real bug-fix commits (['keyword', 'dense', 'rerank'] arms, 1 repeat(s))
- LLM: sie / Qwen/Qwen3.8-27B-FP8 (sie inference)
- SIE models: embed Qwen/Qwen3-Embedding-4B, rerank Qwen/Qwen3-Reranker-4B, extract fastino/gliner2-large-v1
- SIE credits used by this run: 1478 (about $0.015)
- Started 2026-12-07T20:32:12, finished 2026-12-07T20:33:29; FixMate commit uncommitted working tree

Small sample: differences are indicative only. No statistical significance is claimed.

## Retrieval (gold = the function the real fix changed)

| arm | cases | Recall@1 | Recall@5 | Recall@10 | MRR | gold in LLM context | mean latency* |
|---|---|---|---|---|---|---|---|
| keyword | 2 | 0/2 | 0/2 | 1/2 | 0.0833 | 100% | 999 ms |
| dense | 2 | 0/2 | 2/2 | 2/2 | 0.35 | 100% | 487 ms |
| rerank | 2 | 1/2 | 2/2 | 2/2 | 0.625 | 100% | 251 ms |

*Latency is wall time for parse + retrieval in this run, including any SIE responses served from FixMate's local cache, so it understates cold SIE latency.

### Cases where the traceback does not point at the buggy function

| arm | cases | Recall@5 | MRR |
|---|---|---|---|
| keyword | 1 | 0/1 | 0.1667 |
| dense | 1 | 1/1 | 0.2 |
| rerank | 1 | 1/1 | 0.25 |

## End to end (pass@1, verified by pytest in a disposable worktree)

| arm | runs | diagnosis correct | asked instead | valid patch | verified fix | fixes per repeat | target tests passing | mean LLM tokens (in+out) | mean SIE credits | mean time |
|---|---|---|---|---|---|---|---|---|---|---|
| keyword | 2 | 100% | 0% | 100% | 50% | [1] | 50% | 4710+580 | 911 | 39s |
| dense | 2 | 50% | 50% | 50% | 0% | [0] | 0% | 4512+500 | 739 | 33s |
| rerank | 2 | 100% | 50% | 50% | 0% | [0] | 0% | 4262+470 | 567 | 30s |

## Cases

| case | fix commit subject | gold function(s) | traceback points at gold |
|---|---|---|---|
| networkx-0dd5cf259c | Fix write_gexf timeformat for dynamic Graphs (#7914) | networkx/readwrite/gexf.py::GEXFWriter.alter_graph_mode_timeformat | False |
| networkx-d3e018213f | Fixed diameter/radius error for null graphs (#8454) | networkx/algorithms/distance_measures.py::diameter, networkx/algorithms/distance_measures.py::eccentricity, networkx/algorithms/distance_measures.py::radius | True |
