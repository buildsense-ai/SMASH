## 1 Introduction

A fundamental aspect of intelligence is the ability to draw on past experience to guide present decisions.
Large language model (LLM) agents accumulate such experience through sustained interactions with users, tools, and external environments [@Yao2023; @Park2023; @Packer2023; @Wang2024].
As interaction histories grow across sessions, organizing this experience for efficient and reliable reuse becomes increasingly challenging [@Wu2025; @Tavakoli2026; @He2026].
At the time an interaction is recorded, it is often unclear which details will matter to future tasks.
Relevant observations may be omitted during context compaction or share little textual similarity with later queries [@Bao2026; @Xiao2026].
Even when relevant details are preserved, later interactions may invalidate the conditions under which an earlier action was appropriate [@Chao2026; @Jung2026; @Shen2026].
Reliable experience reuse therefore requires agents to recover the context underlying past decisions and constrain subsequent actions when those conditions no longer hold.

Existing approaches to agent memory differ in how they preserve and recover the context of past decisions.
Distilling trajectories into reflections, workflows, or skills makes recurring strategies easier to reuse but requires selecting which details to retain [@Shinn2023; @Zhao2024; @Wang2025a; @Tang2026].
Retrieval over raw histories provides access to finer detail [@Yan2025; @Bao2026], while graph-based methods connect evidence across passages and entities [@Edge2024; @Gutierrez2024; @Gutierrez2025; @Xu2025].
Execution-aware methods also capture tool transitions, resource access, and explicit value reuse [@Li2026HEPM; @Wang2026a].
These relationships can help locate a past action yet leave unclear which observations were available to the model when it chose that action.
When circumstances change, recovering a past record also leaves open whether all prerequisites of the procedure still hold.
Memory systems can track revisions, withdraw unsupported conclusions, and revalidate plans before protected actions [@Rasmussen2025; @Wang2026b; @Chen2026].
During replanning, however, checking each call in isolation can allow an early write to take effect before a later check reveals that the procedure is invalid.

Our key observation is that the structure of agent interactions provides a natural basis for preserving decision context before future information needs are known.
Each model invocation naturally defines a directed hyperedge connecting the observations available to the model with the outputs it generates together.
When session logs preserve invocation boundaries and prompt contents, constructing these hyperedges requires no additional model inference.
Visibility narrows the search for evidence, while explicit or extracted dependency links identify the premises a procedure requires.
With both relations anchored to the same records, an agent can trace a past action back to its context and a later correction forward to the procedures it affects.
Crucially, a record may remain safe to inspect even when the failure of another prerequisite makes acting on it unsafe.

Building on this insight, we introduce SMASH (**S**tructured **M**emory from **A**gent **S**ession **H**ypergraphs), which organizes unmodified session logs for retrieval and dependency enforcement.
SMASH uses a hierarchical index and lexical search to locate relevant records across sessions without external embeddings.
Starting from a retrieved action, it traverses invocation hyperedges and compaction checkpoints backward to recover earlier observations while excluding results from calls issued in parallel with that action.
A separate verification branch selectively checks candidate evidence against the original logs.
SMASH propagates invalidations along recorded dependencies, withholding unsupported conclusions at retrieval time and blocking writes associated with invalidated procedures throughout the task.
Section 2.1 illustrates both mechanisms through a database recovery scenario (Figure 1).

Our work advances the study of agent memory in three complementary ways.

1. **Session hypergraphs (§§2, 3.1).** We formalize a representation that links invocation contexts, compaction checkpoints, and cross-session dependencies to their source records. SMASH constructs the execution hyperedges and deterministic retrieval indices without additional model inference or external embeddings.
2. **Zero-embedding retrieval (§§3.2, 4.2–4.3).** We combine lexical search across sessions with backward traversal within sessions. On simulated `Repo-Compacted-SWE` sessions, traversal improves localization F1 by 12.56 percentage points over a checkpointed dataflow graph without additional search turns. On `LongMemEval-M`, the cross-session index takes 115.4 ms to build, compared with 30.3 seconds for the dense retrieval baseline.
3. **Task-scoped enforcement (§§3.3, 4.1, Appendix A).** We distinguish read access from authorization to write and prove in Lean 4 [@deMoura2021] that blocking is independent of call order for fixed dependencies and call attribution. On MEME v1.1 [@Jung2026], closure withholding raises accuracy from 50.73% to 88.45% compared with row-level storage. In controlled replanning with gold dependencies, task-scoped guarding reduces unsafe writes from 25/48 to 0/48 compared with call-scoped guarding, while 11–14/48 cases remain unsafe under frozen automated extraction.
