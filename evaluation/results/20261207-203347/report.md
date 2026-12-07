# FixMate benchmark report

- Cases: 43 verified real bug-fix commits (['keyword', 'dense', 'rerank'] arms, 3 repeat(s))
- LLM: sie / Qwen/Qwen3.8-27B-FP8 (sie inference)
- SIE models: embed Qwen/Qwen3-Embedding-4B, rerank Qwen/Qwen3-Reranker-4B, extract fastino/gliner2-large-v1
- SIE credits used by this run: 117550 (about $1.175)
- Started 2026-12-07T20:33:47, finished 2026-12-07T21:47:44; FixMate commit uncommitted working tree

Small sample: differences are indicative only. No statistical significance is claimed.

## Retrieval (gold = the function the real fix changed)

| arm | cases | Recall@1 | Recall@5 | Recall@10 | MRR | gold in LLM context | mean latency* |
|---|---|---|---|---|---|---|---|
| keyword | 43 | 25/43 | 32/43 | 37/43 | 0.663 | 84% | 1391 ms |
| dense | 43 | 26/43 | 39/43 | 41/43 | 0.7374 | 91% | 86 ms |
| rerank | 43 | 31/43 | 39/43 | 40/43 | 0.7921 | 91% | 47 ms |

*Latency is wall time for parse + retrieval in this run, including any SIE responses served from FixMate's local cache, so it understates cold SIE latency.

### Cases where the traceback does not point at the buggy function

| arm | cases | Recall@5 | MRR |
|---|---|---|---|
| keyword | 32 | 22/32 | 0.6331 |
| dense | 32 | 28/32 | 0.7253 |
| rerank | 32 | 28/32 | 0.744 |

## End to end (pass@1, verified by pytest in a disposable worktree)

| arm | runs | diagnosis correct | asked instead | valid patch | verified fix | fixes per repeat | target tests passing | mean LLM tokens (in+out) | mean SIE credits | mean time |
|---|---|---|---|---|---|---|---|---|---|---|
| keyword | 129 | 67% | 20% | 56% | 17% | [9, 7, 6] | 18% | 4653+696 | 930 | 34s |
| dense | 129 | 72% | 17% | 66% | 15% | [8, 5, 6] | 20% | 4814+719 | 889 | 33s |
| rerank | 129 | 77% | 15% | 65% | 26% | [11, 10, 12] | 26% | 4941+649 | 898 | 34s |

## Cases

| case | fix commit subject | gold function(s) | traceback points at gold |
|---|---|---|---|
| networkx-010548255c | BUG: capacity_scaling raises NetworkXUnfeasible on infeasible demands  | networkx/algorithms/flow/capacityscaling.py::capacity_scaling | False |
| networkx-0a58c91965 | Refactored the working of chordless_cycles to handle self loops (#7901 | networkx/algorithms/cycles.py::chordless_cycles | False |
| networkx-0dd5cf259c | Fix write_gexf timeformat for dynamic Graphs (#7914) | networkx/readwrite/gexf.py::GEXFWriter.alter_graph_mode_timeformat | False |
| networkx-0e3f58edd8 | BUG: Group betweenness centrality counts paths incorrectly for directe | networkx/algorithms/centrality/group.py::group_betweenness_centrality | False |
| networkx-139259c6c5 | Fix ISMAGS ignoring matches when graph has extra node/edge colors (gh- | networkx/algorithms/isomorphism/ismags.py::ISMAGS.create_aligned_partitions | False |
| networkx-1515862e8e | BUG: allow graphs with nonstandard node labels in FISTA (#8332) | networkx/algorithms/approximation/density.py::_fractional_peeling | True |
| networkx-1828adac86 | Fixed the return type from an empty dict to an empty set (#7910) | networkx/algorithms/connectivity/cuts.py::minimum_st_node_cut | False |
| networkx-2aecdbdd18 | BUG: reverse the map returned by vf2pp functions (#8813) | networkx/algorithms/isomorphism/vf2pp.py::_all_morphisms, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_all_isomorphisms, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_all_monomorphisms, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_all_subgraph_isomorphisms, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_isomorphism, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_monomorphism, networkx/algorithms/isomorphism/vf2pp.py::vf2pp_subgraph_isomorphism | False |
| networkx-2fbfa1447c | FIX: Validate chordality in chordal_graph_cliques (#9037) | networkx/algorithms/chordal.py::chordal_graph_cliques | False |
| networkx-3639ef47c0 | Fix `random_degree_sequence_graph` when input is an iterator (#7979) | networkx/generators/degree_seq.py::DegreeSequenceRandomGraph.__init__ | False |
| networkx-36d7ba36a4 | Fix node attributes on lattice graphs (#8311) | networkx/generators/lattice.py::hexagonal_lattice_graph, networkx/generators/lattice.py::triangular_lattice_graph | False |
| networkx-46a639aeb9 | BUG: fix SpanningTreeIterator AttributeError when using next() directl | networkx/algorithms/tree/mst.py::SpanningTreeIterator.__init__, networkx/algorithms/tree/mst.py::SpanningTreeIterator.__iter__, networkx/algorithms/tree/mst.py::SpanningTreeIterator.__next__ | True |
| networkx-56c7b0d0b6 | BUG: Fix vf2 handling of isomorphism_iter with isolated subgraph nodes | networkx/algorithms/isomorphism/isomorphvf2.py::GraphMatcher.is_isomorphic, networkx/algorithms/isomorphism/isomorphvf2.py::GraphMatcher.isomorphisms_iter | False |
| networkx-59c5d203cf | fix: circular_ladder_graph edge cases for n < 2 (#8399) | networkx/generators/classic.py::circular_ladder_graph | False |
| networkx-5cfb44f7af | BUG: Raise on directed graphs in `nx.find_cliques_recursive` (#8211) | networkx/algorithms/clique.py::find_cliques_recursive | False |
| networkx-5f9d15fb7e | BUG: preserve node degrees during double edge swaps with self-loops (# | networkx/algorithms/swap.py::connected_double_edge_swap, networkx/algorithms/swap.py::double_edge_swap | False |
| networkx-675034adb1 | [BUG][PERF] Fix ISMAGS directed matching and monomorphism overhead (#8 | networkx/algorithms/isomorphism/ismags.py::ISMAGS._map_nodes, networkx/algorithms/isomorphism/ismags.py::ISMAGS.is_monomorphic, networkx/algorithms/isomorphism/ismags.py::ISMAGS.monomorphisms_iter | False |
| networkx-6855cd5869 | Fix: weisfeiler_lehman_graph_hash drops directed edge-label prefixes c | networkx/algorithms/graph_hashing.py::_neighborhood_aggregate_directed, networkx/algorithms/graph_hashing.py::weisfeiler_lehman_graph_hash, networkx/algorithms/graph_hashing.py::weisfeiler_lehman_subgraph_hashes | False |
| networkx-6eb2a1db96 | Raise NetworkXError on unknown attribute class in GEXF reader (#8818) | networkx/readwrite/gexf.py::GEXFReader.make_graph | True |
| networkx-73cb92bbae | BUG: group betweenness gives incorrect values for undirected connected | networkx/algorithms/centrality/group.py::group_betweenness_centrality | False |
| networkx-772c8dcf1f | Bug: Floyd Warshall: resolved self positive loop bug introduced in #83 | networkx/algorithms/shortest_paths/dense.py::_init_pred_dist | False |
| networkx-7768b9273e | Fix handling of faux_infinite values in network_simplex (#7796) | networkx/algorithms/flow/networksimplex.py::network_simplex | True |
| networkx-7c35210a95 | fix: add suggestions from #8021 and #8029 to `is_aperiodic` (#8148) | networkx/algorithms/dag.py::is_aperiodic | True |
| networkx-8e0b38e1a1 | BUG: Handle KeyErrors in directed not strongly-connected group_between | networkx/algorithms/centrality/group.py::group_betweenness_centrality | True |
| networkx-9e33b118bf | Fix edge case in ISMAGS symmetry detection (#8055) | networkx/algorithms/isomorphism/ismags.py::ISMAGS._process_ordered_pair_partitions | True |
| networkx-a453c96a37 | Raise ValueError in `write_gexf` for mixed typed attributes (#8549) | networkx/readwrite/gexf.py::GEXFWriter.get_attr_id, networkx/readwrite/gexf.py::generate_gexf, networkx/readwrite/gexf.py::write_gexf | False |
| networkx-a9c8113b85 | Fix cost function in min_weighted_dominating_set (#8531) | networkx/algorithms/approximation/dominating_set.py::min_weighted_dominating_set | False |
| networkx-aab0380830 | Fix behavior for iterable `sources` argument in `bfs_layers` (#8013) | networkx/algorithms/traversal/breadth_first_search.py::bfs_layers | False |
| networkx-b3148fa6ec | BUG: fix ISMAGS self-loops error (#8519) | networkx/algorithms/isomorphism/ismags.py::ISMAGS._get_node_color_candidate_sets | False |
| networkx-b3c9b00aaa | Fix sparse heuristic not applied to diagonal blocks in stochastic_bloc | networkx/generators/community.py::stochastic_block_model | False |
| networkx-b9df494909 | Fix BC scaling for source nodes with k and endpoints=False (#7949) | networkx/algorithms/centrality/betweenness.py::_rescale, networkx/algorithms/centrality/betweenness.py::betweenness_centrality | False |
| networkx-c1ebe046ec | BUG: group betweenness centrality changes output with reorder of input | networkx/algorithms/centrality/group.py::group_betweenness_centrality | False |
| networkx-c279073cc3 | BUG: Group betweenness skips adjustments if any sigma is zero (#8881) | networkx/algorithms/centrality/group.py::group_betweenness_centrality | False |
| networkx-c94928ed94 | fix: handle empty candidate sets in ISMAGS.largest_common_subgraph (#8 | networkx/algorithms/isomorphism/ismags.py::ISMAGS.largest_common_subgraph | True |
| networkx-d3e018213f | Fixed diameter/radius error for null graphs (#8454) | networkx/algorithms/distance_measures.py::diameter, networkx/algorithms/distance_measures.py::eccentricity, networkx/algorithms/distance_measures.py::radius | True |
| networkx-d46d572a1a | Floyd warshall: raises error if negative cycle is found (#8440) | networkx/algorithms/shortest_paths/dense.py::_init_pred_dist, networkx/algorithms/shortest_paths/dense.py::floyd_warshall, networkx/algorithms/shortest_paths/dense.py::floyd_warshall_numpy, networkx/algorithms/shortest_paths/dense.py::floyd_warshall_predecessor_and_distance, networkx/algorithms/shortest_paths/dense.py::floyd_warshall_tree | False |
| networkx-d607f229f5 | Fix bc scale with k endpoints (#7908) | networkx/algorithms/centrality/betweenness.py::_rescale, networkx/algorithms/centrality/betweenness.py::betweenness_centrality | False |
| networkx-d6350c95ad | DEP: Raise an exception for k_core functions with multigraphs. (#7831) | networkx/algorithms/core.py::k_core, networkx/algorithms/core.py::k_corona, networkx/algorithms/core.py::k_crust, networkx/algorithms/core.py::k_shell | False |
| networkx-d8081795e1 | BUG: Fix k_components losing or truncating k-components (#8734) | networkx/algorithms/connectivity/kcomponents.py::_generate_partition, networkx/algorithms/connectivity/kcomponents.py::_reconstruct_k_components | False |
| networkx-e2140f7b00 | Enforce correct graph types for graph matchers (#8043) | networkx/algorithms/isomorphism/isomorphvf2.py::DiGraphMatcher.candidate_pairs_iter, networkx/algorithms/isomorphism/isomorphvf2.py::GraphMatcher.__init__, networkx/algorithms/isomorphism/isomorphvf2.py::GraphMatcher.reset_recursion_limit | False |
| networkx-e3542acf18 | BUG: graph6 format invariant to trailing newline. (#7941) | networkx/readwrite/graph6.py::from_graph6_bytes | True |
| networkx-e9eac8a7e0 | Fix: bug with mean degree part of geometric_soft_configuration_model ( | networkx/generators/geometric.py::geometric_soft_configuration_graph | True |
| networkx-ee458799cd | Fix bug when assigning list to `nx.config.backend_priority` (#8034) | networkx/utils/configs.py::NetworkXConfig._on_setattr | False |
