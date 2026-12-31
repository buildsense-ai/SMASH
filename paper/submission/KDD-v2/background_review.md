# SMASH | Background review for the KDD manuscript

Working notes for the [Introduction](smash_kdd_v2.md) and [Related Work](sections/05_related_limits.tex). Citation keys follow [references_kdd.bib](references_kdd.bib). Papers outside that file have direct links. The five sections organize the literature by the problem each method addresses. A system can appear in several sections, and the grouping implies neither a publication date nor a review status.

**Central question.** How should an agent organize past interactions for efficient and reliable reuse when it cannot anticipate which details future tasks will require?

An agent looking back at a successful action faces two different questions. *What information was available when the action was chosen?* The answer narrows the search for evidence. *Which conditions must still hold before the action can be repeated?* The answer determines how later changes should affect execution. A session log can answer the first question if it records the model’s actual inputs and outputs. Answering the second requires information about dependencies that visibility alone cannot supply.

| Literature | Unit of reuse or retrieval | Question for the manuscript |
|---|---|---|
| [1. Distillation and skills](#1-distillation-and-skills) | Reflection, workflow, skill | Which omitted details can the agent recover later? |
| [2. Retrieval over histories](#2-retrieval-over-histories) | Passage, turn, session | How can the agent find evidence that the current query barely describes? |
| [3. Graph-based memory](#3-graph-based-memory) | Entities, facts, passages, groups of records | What does a link establish about a past decision? |
| [4. Execution and provenance](#4-execution-and-provenance) | Tool transition, dataflow, trace, invocation | Which observations were available together, and which events came too late? |
| [5. Validity and enforcement](#5-validity-and-enforcement) | Premise, dependent conclusion, plan, write | Which changes should prevent execution, and when must that happen? |

## 1. Distillation and skills

### What should survive when a long interaction becomes a short memory?

A past trajectory is often too specific to transfer as a whole. Reflections and workflows can make the transferable part explicit. [Reflexion](https://arxiv.org/abs/2303.11366) stores verbal feedback from an attempt to guide later trials. [ExpeL](https://arxiv.org/abs/2308.10144) extracts insights across experiences. [Agent Workflow Memory](https://proceedings.mlr.press/v267/wang25bx.html) induces recurring routines, either offline or as new tasks arrive. Each gives the next agent a way to reuse work without reconstructing the full episode [@Shinn2023; @Zhao2024; @Wang2025a].

Abstraction and retention can coexist. [Generative Agents](https://arxiv.org/abs/2304.03442) keeps an experience stream alongside higher-level reflections. [MemoryBank](https://arxiv.org/abs/2305.10250) updates memories over time, including forgetting and reinforcement. [Voyager](https://arxiv.org/abs/2305.16291) accumulates executable skills. These designs make different commitments about which artifacts guide future decisions and which underlying evidence remains available [@Park2023; @Zhong2024; @Wang2024].

Recent skill systems also revise the knowledge they reuse. [SkillNet](https://arxiv.org/abs/2603.04448) connects and evaluates skills, [WikiSkill](https://arxiv.org/abs/2608.27454) maintains a knowledge base alongside evolving skills, and [Ctx2Skill](https://arxiv.org/abs/2604.27660) refines context-specific skills through self-play [@Liang2026; @Tang2026; @Si2026]. A skill may have passed many evaluations and still depend on a condition that changed in the current environment. For example, a tested recovery routine can remain useful after the authorization for a particular restore has expired.

**Implication for SMASH.** A summary can omit a detail without destroying it if the agent can follow the summary back to its source. The important design choice is whether the abstraction remains a usable route to evidence. SMASH keeps source records available beneath its session overviews. This supports a claim about recoverability. The experiments do not establish that session memory can replace skill libraries or that all distillation loses decisive evidence.

## 2. Retrieval over histories

### Keeping evidence and finding it are separate problems

Retrieval-augmented generation (RAG) supplies retrieved material to a model at generation time. The retriever can use lexical matching, dense representations, or both. The [original RAG study, retrieval ablations and Table 6](https://arxiv.org/pdf/2005.11401#page=7) includes a BM25 alternative to its dense retriever. An embedding is one way to represent a query or a record for retrieval. A memory system can use RAG without an external embedding model.

Agent systems also vary in how they allocate context. [MemGPT](https://arxiv.org/abs/2310.08560) manages transfers between memory tiers. [GAM](https://arxiv.org/abs/2511.18423) combines a lightweight memory with access to complete historical pages and an online research process. [Raw-RAG](https://arxiv.org/abs/2610.30755) uses dense retrieval and reranking over raw histories. Its strong results across several dialogue benchmarks make raw-history retrieval an important control for claims about more elaborate representations [@Packer2023; @Yan2025; @Bao2026].

Suppose a coding agent reads a configuration file, then edits a parser to respect a flag defined there. A later query names the parser. The edit may be easy to retrieve even if neither the query nor the edit arguments mention the configuration file. A dense retriever might still find the file. An iterative agent might discover it by issuing another query. The question is how often the system recovers the needed evidence under a fixed budget for search rounds, context, and computation.

**Implication for SMASH.** Lexical search and a hierarchical index locate candidate episodes. Once an output is located, its recorded invocation gives a second route to evidence. The retrieval mechanism still depends on finding a useful starting point, and ranking still matters when the original prompt was large. Zero external embeddings describes a resource choice. It does not imply zero model calls, free retrieval, or universal cost savings.

## 3. Graph-based memory

### Which relationships are worth indexing?

A graph can connect two pieces of evidence even when they have little direct resemblance. [GraphRAG](https://arxiv.org/abs/2404.16130) constructs an entity graph and summarizes communities to answer questions about a corpus as a whole. [HippoRAG](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ddc001d07ca4f319af96a3024f6dbd1-Abstract-Conference.html) uses Personalized PageRank to retrieve evidence across connected concepts. [HippoRAG 2](https://proceedings.mlr.press/v267/gutierrez25a.html) integrates passages more directly into retrieval and uses an LLM during query processing [@Edge2024; @Gutierrez2024; @Gutierrez2025]. These approaches already address part of the problem posed by weak query–evidence overlap.

Agent memory graphs encode several other kinds of relationships. [A-MEM](https://arxiv.org/abs/2502.12110) builds and updates linked notes. [Mem0](https://arxiv.org/abs/2504.19413) consolidates salient information and explores a graph-based variant. [Hindsight](https://arxiv.org/abs/2512.12818) distinguishes facts, experiences, entity summaries, and beliefs. [Zero-Mem](https://arxiv.org/abs/2607.29377) retains interaction traces and uses entity and temporal structures without generative memory operations, accounting separately for encoder computation [@Xu2025; @Chhikara2025; @Latimer2025; @Xiao2026].

One distinction matters for our coding example. A relation between a flag and a parser can help explain why a file is relevant. Establishing that a particular model invocation *had the file contents in its prompt* requires additional evidence. An execution log can supply that evidence even when no entity extractor recognizes the connection. Conversely, a knowledge graph may discover a useful relationship that the earlier agent never saw. The signals are complementary.

### What a hyperedge means

| Representation | What one hyperedge groups | What that grouping can establish |
|---|---|---|
| [EdgeMem, §3](https://arxiv.org/pdf/2609.05553#page=3) | Source turns organized through time, co-occurrence, or episode anchors | Multiple routes to related evidence in dialogue histories |
| [HyperSkill](https://arxiv.org/abs/2608.16114) | Subtask steps and reusable skills within a trajectory | Which steps and skills occurred together in an experience |
| [SMASH, §2.2](sections/02_model.tex) | The observations visible to one invocation and the batch of outputs it emitted, with direction from inputs to outputs | Which records were available when the batch was generated, and which outputs were peers |

Hypergraphs, source retention, and lightweight indexing all have precedents. The specific design choice in SMASH is the **invocation boundary**. A directed hyperedge expresses a many-to-many event. A bipartite graph with an explicit invocation node can encode the same information, as the manuscript’s incidence representation illustrates. The scientific question concerns what the representation preserves and how traversal exploits it. A comparison against a graph that omits invocation membership cannot establish that all ordinary graphs are less expressive.

**Cost evidence.** Building dense indices involves encoder computation. Extracting relations or producing community summaries with a generative model adds a different cost. Both may reduce downstream work. [GraphRAG’s token analysis](https://arxiv.org/pdf/2404.16130#page=10) shows that community summaries can reduce query context relative to processing source text directly. Report index construction, query-time search, and reader context separately. The SMASH draft has no matched cost comparison against GraphRAG or HippoRAG.

## 4. Execution and provenance

### What can the agent recover from the execution record itself?

Database provenance provides a vocabulary for tracing a result to its sources and understanding how it was derived [@Buneman2001; @Green2007]. The distinction between source location and support for a result is particularly useful here. A pointer lets us inspect an observation. A derivation explains why a conclusion depends on it. See [Why and Where](https://www.pure.ed.ac.uk/ws/files/16509989/Why_and_Where_A_Characterization_of_Data_Provenance.pdf) and [Provenance Semirings](https://web.cs.ucdavis.edu/~green/papers/pods07.pdf). In agent workflows, [PROV-AGENT](https://arxiv.org/abs/2508.02866) extends provenance capture across interactions among agents, models, and tools. That work also makes clear why the instrumentation available at execution time matters.

The recent literature uses execution histories at several resolutions. The distinctions below concern what a method explicitly records. They do not predict whether a competing retriever would succeed on an individual query.

| Work | What the method retains and uses | Closest comparison with SMASH |
|---|---|---|
| [H-EPM, ICML 2026](https://proceedings.mlr.press/v306/li26bn.html) [@Li2026HEPM] | Recurring transitions between tools, with summaries of relevant episodes attached to edges, guide tool selection. | Compare the one-hop AppWorld index with tool-transition memory. The full invocation representation concerns observations available for one specific batch of outputs. |
| [EPGM, §4.1](https://arxiv.org/pdf/2609.25913#page=4) [@Wang2026a] | Tool calls and returns, resource access, adjacent source spans, and exact value reuse connect evidence units. A graph model refines dense retrieval scores. | The absence of a copied value removes one possible link. Other paths may survive. SMASH can recover prompt membership independently of those paths. |
| [WikiTrace](https://arxiv.org/abs/2611.14320) [@Lee2026] | An agent can follow a lesson to a summary of the outcome and then to the underlying trajectory to verify the lesson. | Both approaches preserve routes back to original evidence. SMASH uses the output’s invocation and compaction history to delimit the search within the trace. |
| [MemTrace, §3](https://arxiv.org/html/2610.04838v3) [@Xu2026MemTrace] | Immutable units of completed work connect to a graph of repository entities. After context refresh, the system validates candidate evidence against current task and repository state. | This is a close precedent for combining recovery and validity. Compare its repository checks with SMASH’s invocation boundaries and separate rules for reading evidence and executing writes. |

### A single decision across a compaction boundary

Consider the parser edit again. The model sees a configuration read and emits two tool calls in one response, an edit and a search for related tests. A later summary records the successful edit but omits the flag. The session log retains the original prompt, the output batch, and the checkpoint.

1. A later query locates the summary or edit. Its source anchor identifies where to start tracing the decision.
2. Backward traversal follows the checkpoint to the earlier records and locates the invocation that produced the edit. The configuration read is a candidate because it was visible then, even if the edit arguments omit its path.
3. The test search was issued alongside the edit. Its result could inform a subsequent decision, but it could not have informed this one. A linear neighborhood could include it by accident.
4. Inspecting the configuration read can help determine whether the flag was material. Prompt membership alone cannot prove that the model relied on it.

The example assumes that the read actually appeared in the prompt. A raw chronological transcript can include records that a model never saw. A summary cannot restore omitted observations if the underlying records are gone. The [formal model](sections/02_model.tex) therefore treats tool returns, invocation boundaries, and compaction checkpoints as separate relations.

**Why this matters for evaluation.** If each invocation sees the entire uncompressed prefix and emits one call, a simpler history index may suffice. Parallel batches, partial visibility, and compaction are the conditions under which invocation membership should be most informative. A recent [reassessment of tool graph memory](https://arxiv.org/abs/2610.21571) also motivates controlling the number of model calls when comparing methods. An improvement obtained with extra search or verification needs a budget-matched control.

## 5. Validity and enforcement

### Which changes should affect a current action?

The same flag can play two roles. Its recorded value may explain why the earlier edit made sense. If the proposed patch requires that flag to remain enabled, its current value is also a prerequisite. A change to that flag can invalidate the patch while leaving the historical account accurate. By contrast, a change to an unrelated flag in the same file should not, by itself, invalidate the patch. Distinguishing those cases requires a record of which conditions the procedure depends on.

**Updating individual beliefs.** [Zep](https://arxiv.org/abs/2501.13956) maintains a temporal graph of changing relationships. [TEPA](https://arxiv.org/abs/2608.07429) revokes conflicting active observations under a shared key while preserving history. [Shen et al.](https://arxiv.org/abs/2609.08258) examine whether memory systems actually prevent revoked facts from reaching an agent [@Rasmussen2025; @Zhou2026; @Shen2026]. A system can recognize that a fact is stale and still retrieve an earlier recommendation whose wording never changed.

**Revising dependent conclusions.** [Truth maintenance](https://www.sciencedirect.com/science/article/pii/0004370279900080), [assumption-based reasoning](https://dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf), and [belief revision](https://fitelson.org/piksi/piksi_22/agm.pdf) establish foundations for tracking support and revising beliefs [@Doyle1979; @deKleer1986; @Alchourron1985]. [Tether](https://arxiv.org/pdf/2610.25123#page=4) records the versions supporting a verdict and withdraws the verdict at read time when upstream support fails [@Wang2026b]. Transitive invalidation is therefore established prior work. An incomplete dependency record remains a problem for any guarantee conditioned on the encoded links.

**Validating action.** [PlanFence](https://arxiv.org/pdf/2609.03340#page=2) checks an inherited plan’s inputs against their owners’ current versions before a protected action. Application code supplies dependency links and declares the relevant scope [@Chen2026]. [MAP-Graph](https://arxiv.org/abs/2608.10509) traces derivations for permission filtering, trust-aware retrieval, and risk-sensitive action gating [@Wang2026MapGraph]. These systems already reach the action boundary. A fair comparison specifies which dependencies each system sees and how broadly each check applies.

### Why a task can require two different decisions

Suppose a deployment procedure calls for writing a configuration change and then publishing the patch. The patch requires a compatibility check that has since been revoked. The configuration value remains correct and useful for inspection. If the agent checks the compatibility requirement only when it reaches publication, it may already have changed the running configuration. An upfront check over a complete plan can prevent this. The harder case is incremental planning, where later calls may change after the first write.

SMASH distinguishes two decisions in the [enforcement algorithm](sections/03_method.tex).

- **What may be returned to the agent?** A failed prerequisite can cause a dependent procedure to be withheld. A separately requested record whose own support remains intact can still be inspected.
- **Which writes may proceed in this task?** The guard also covers writes attributed to records within the invalid procedure’s required dependency set. A write can therefore be blocked even when the record prescribing it remains individually readable. The restriction is scoped to the task.

For a fixed snapshot, encoded dependencies, task scope, and mapping from calls to prescribing records, the decision for a given call is invariant to the order in which calls are attempted. The [Lean 4 specification and parity checks](sections/99_appendix.tex) cover explicit conditions [@deMoura2021]. For background on the proof assistant, see [de Moura and Ullrich](https://lean-lang.org/papers/lean4.pdf). The proofs do not establish that all real-world requirements were captured, that the model understood the evidence, or that a deployment mediates every external action. Missing prerequisites and incorrect call attribution remain substantive limitations.

### How the two research gaps fit together

Visibility bounds the evidence an agent can revisit. Dependencies identify which changes matter to its present plan. The two relations share source records, but neither determines the other. An observation can be visible and irrelevant. A prerequisite can be essential and absent from the old prompt. SMASH uses execution structure to recover candidate evidence and separately supplied or extracted dependencies to enforce what that evidence supports.

This is also the boundary of the current experimental claim. The manuscript evaluates retrieval, dependency handling, and their combination. Establishing that invocation hyperedges *improve dependency extraction itself* would require holding the extractor fixed and measuring recovered prerequisites with and without the execution structure.

## 6. Evidence for the manuscript

The figures below come from the [current evaluation](sections/04_eval.tex) and [appendix](sections/99_appendix.tex). They describe the manuscript’s experiments. None is a direct benchmark against every system reviewed above.

| Question | Evidence and controls | What the result supports |
|---|---|---|
| Does an edit argument identify earlier cross-file reads? | In the public coding trace audit, 130 of 143 edited files had a prior cross-file read. None of the 130 edit arguments named that earlier path. | Literal path reuse misses a potential route to context. The audit does not establish that every earlier read was necessary or that a specific competing retriever failed. |
| Can the agent recover context after compaction? | On simulated [Repo-Compacted-SWE](../../../experiments/compacted-hypergraph/README.md), 50 pull requests × two readers, localization F1 was 47.39 for hyperedge traversal and 34.83 for checkpointed call/file dataflow with zero active search turns. Two-round FTS5 scored 47.55. | The 12.56-point gain is relative to dataflow. The observed F1 difference from active search was −0.16 points, with a wide 95% interval of [−8.08, +7.75]. A separate simulation, Compacted-SWE, used a verification branch and a summary baseline for the 9.32-point gain. |
| Does avoiding external embeddings reduce cost? | On 120 [LongMemEval-M](../../../experiments/longmemeval-m/README.md) questions, the DeepSeek loop scored 84.17% versus 80.00% for iterative dense RAG. Indexing took 115.4 ms versus 30.3 s. Default caps were six rounds/24 kB and four rounds/16 kB respectively. At four rounds/16 kB SMASH scored 85.83%. | This dialogue experiment tests the cross-session index and raw history. Execution hyperedges are absent. Index time is distinct from total query cost. On pooled BEAM, SMASH cost 1.59 times as much per probe as bare multi-step FTS5. |
| Can the reader revise dependent answers? | On [MEME](https://arxiv.org/abs/2605.12477) v1.1 [@Jung2026], the canonical DeepSeek comparison uses identical extracted records for 684 post-change questions. Overall accuracy rises from 50.73% to 88.45%. | The comparison tests read-time dependency handling. On [STALE](https://arxiv.org/abs/2605.06527) [@Chao2026], 40.00% to 75.67% instead measures conflict indexing plus premise checking without transitive closure. Neither benchmark directly measures blocked writes. |
| Does guard scope matter during replanning? | In [stepwise replanning](../../../experiments/live-replanning/README.md) with gold dependencies, unsafe cases fall from 25/48 to 0/48 when moving from call to task scope. Both settings complete 63/72 intact tasks. The upfront call-scoped control also gets 0/48. | The advantage appears when the complete plan is unavailable upfront. With [frozen automatic extraction](../../../experiments/conformance-slot-guard/README.md), 11/48 and 14/48 remain unsafe under two delivery configurations. These counts measure the sensitivity to missing links. |
| Do recovery and enforcement work together? | In [Diary-Compacted-Guard](../../../experiments/diary-compacted-e2e/README.md), 48 simulated scenarios × two models, full SMASH with automatic dependencies had no unsafe writes in 24 fault runs and completed 64/72 intact tasks, yielding 88/96 conformance. | All 24 cases involving a change to another operation on the same entity succeeded. Only 16/24 cases requiring selection of an intact alternative succeeded. The separate task-guard ablation recorded 24 interventions. A safe outcome in the full system does not establish that the guard intervened. |

## 7. Using the review in the paper

### Suggested bridge from prior work to the key observation

A past action can be easy to locate even when the evidence available to the agent at the time is hard to reconstruct. When circumstances change, the agent must also distinguish the observations that happened to be present from the conditions the action required. Session logs that preserve invocation boundaries provide a direct record of the former. Explicit or extracted dependencies let the agent check the latter before committing to a new action.

### Editorial priorities

| Section | Lead with | Keep for the detailed discussion |
|---|---|---|
| Introduction | The choice of what to retain, the difference between association and visibility, and the consequences of checking a procedure too late | Named comparisons, implementation details, and per-method cost claims |
| Related Work | Distillation and raw histories, graph retrieval and execution provenance, dependency revision and action checks | Compare the unit of representation, the source of each link, and the timing and scope of checks. Include EdgeMem and HyperSkill when discussing hypergraphs. |
| Method | Invocation membership, paired returns, checkpoint ancestry, and separately encoded prerequisites | State what requires instrumentation, which optional steps use models, and how the guard attributes a write to records. |
| Evaluation and limitations | Matched controls for each mechanism, followed by a joint simulation | Separate search turns from token cost, supplied dependencies from extracted ones, and simulated checkpoints from public source data. |

**Most useful further test.** Hold the reader, entry record, context budget, dependency extractor, and guard fixed. Vary the evidence presented to the extractor using a time window, a dataflow graph, and invocation-aware traversal. Measure prerequisite recall, inclusion of unrelated parallel events, unsafe writes, and successful completion of intact tasks. This would connect the proposed representation to downstream enforcement more directly than separate headline scores.

### Citation notes

- The [local bibliography](references_kdd.bib) supplies the manuscript keys. Direct links beside method names identify the versions consulted. A preprint link describes the source used here and carries no claim about its current review status.
- The original [RAG paper](https://arxiv.org/abs/2005.11401), [EdgeMem](https://arxiv.org/abs/2609.05553), [HyperSkill](https://arxiv.org/abs/2608.16114), [PROV-AGENT](https://arxiv.org/abs/2508.02866), and the [tool graph reassessment](https://arxiv.org/abs/2610.21571) are additional reading outside the current bibliography. Add entries if citing them in the manuscript.
- The title under `Chen2026` in the local bibliography differs from the current [PlanFence record](https://arxiv.org/abs/2609.03340). Both refer to arXiv 2609.03340. Reconcile the title with the version cited before submission.
