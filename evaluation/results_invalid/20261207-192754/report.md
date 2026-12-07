# FixMate benchmark report

- Cases: 1 verified real bug-fix commits (['keyword', 'dense', 'rerank'] arms, 1 repeat(s))
- LLM: sie / Qwen/Qwen3.8-27B-FP8 (sie inference)
- SIE models: embed Qwen/Qwen3-Embedding-4B, rerank Qwen/Qwen3-Reranker-4B, extract fastino/gliner2-large-v1
- SIE credits used by this run: 914 (about $0.009)
- Started 2026-12-07T19:27:54, finished 2026-12-07T19:28:32; FixMate commit uncommitted working tree

Small sample: differences are indicative only. No statistical significance is claimed.

## Retrieval (gold = the function the real fix changed)

| arm | cases | Recall@1 | Recall@5 | Recall@10 | MRR | gold in LLM context | mean latency* |
|---|---|---|---|---|---|---|---|
| keyword | 1 | 1/1 | 1/1 | 1/1 | 1.0 | 100% | 645 ms |
| dense | 1 | 0/1 | 1/1 | 1/1 | 0.5 | 100% | 3 ms |
| rerank | 1 | 1/1 | 1/1 | 1/1 | 1.0 | 100% | 20 ms |

*Latency is wall time for parse + retrieval in this run, including any SIE responses served from FixMate's local cache, so it understates cold SIE latency.

## End to end (pass@1, verified by pytest in a disposable worktree)

| arm | runs | diagnosis correct | asked instead | valid patch | verified fix | fixes per repeat | target tests passing | mean LLM tokens (in+out) | mean SIE credits | mean time |
|---|---|---|---|---|---|---|---|---|---|---|
| keyword | 1 | 100% | 0% | 100% | 0% | [0] | 0% | 6060+505 | 914 | 36s |
| dense | 1 | 100% | 0% | 100% | 0% | [0] | 0% | 6348+535 | 914 | 35s |
| rerank | 1 | 100% | 0% | 100% | 0% | [0] | 0% | 6435+589 | 914 | 37s |

## Cases

| case | fix commit subject | gold function(s) | traceback points at gold |
|---|---|---|---|
| networkx-8e0b38e1a1 | BUG: Handle KeyErrors in directed not strongly-connected group_between | networkx/algorithms/centrality/group.py::group_betweenness_centrality | True |
