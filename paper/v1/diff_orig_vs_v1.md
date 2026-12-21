# Diff: 原版 `paper/smash.tex` vs. 修订版 `paper/v1/smash_review_v1.tex`

> 说明：Sections 3–6 及 Appendix A 正文实质内容未改（仅将引用键由语义命名统一为 `AuthorYear` 格式，并补充了 `Wang2026a` [EPGM]、`Wang2026b` [Tether]、`Chen2026` [PlanFence] 三个 BibTeX 条目）。以下展示 **Preamble 至 Section 2** 的完整逐行差异与中文导读。

## 修改总览

1. **编译兼容（Line 1–14）：** 顶部加入 `\def\reviewdraft{}`，用 `\ifdefined\XeTeXrevision\else\pdfoutput=1\fi` 兼容 `pdflatex` 与 `tectonic`，并加 `\graphicspath{{../}}` 指向 `paper/figures/`。
2. **Abstract（重整）：** 从原版约 270 词、4 个未定义符号精简至约 229 词；从“隐含前提缺失 + 部分执行风险”切入，明确分离“独立机制评测 vs. 耦合评测”，补齐 `Repo-Compacted-SWE` (`+12.56 pp`)、`SMASH-Conformance` (`25/48 → 0/48` 金标 / `11–14/48` 自动抽取) 与 `Diary-Compacted-Guard` (`91.7%`, `0` 误写)。
3. **Section 1 Introduction（结构重构）：**
   - **P1 漏斗开篇：** 去掉原版冷启动数据库案例，改从长程 Agent 经验复用切入，收束到“找回过去决策条件 + 约束条件失效后的后续动作”。
   - **P2 研究缺口：** 合并检索缺口与执行缺口；承认 `EPGM`（`Wang2026a`）、`Tether`（`Wang2026b`）、`PlanFence`（`Chen2026`），指出无参数重叠的跨步依赖、并行兄弟调用混入以及逐步重规划下的部分执行漏洞。
   - **P3 核心洞察：** 点出日志保留调用边界即可机械重建超边，且“某条记录可以仍然允许被查看，但不再足以支撑当前任务里的写操作”。
   - **P4 SMASH 概述：** 去掉符号堆砌与重复超边定义，用清晰语言讲清会内回溯与任务级写拦截，并将完整案例指向 §2.1。
   - **Contributions：** 改为 3 条精炼研究主张，每条配 1 个最核心准确的数据锚点（去掉 `LoCoMo 21.6 pp` 过度归因；把 `MEME v1.1` 与写拦截实验区分清楚）。
4. **Section 2（最小外科手术微调）：**
   - **§2.1：** 改为首次正式引入 `inventory-db-us` 案例（不再写 `Returning to... from §1`），并在第二条补上“即使读到共享正常记录，写边界仍按任务级拦截（与调用顺序无关）”。
   - **Def 1：** `ground truth` → `authoritative source record`。
   - **Def 2：** `ReAct model call` → `logged model invocation`；`append-only ordinal` → `append-only step ordinal`。
   - **Def 3：** 补充节点三元组坐标 `(doc(u), rev(u), eid(u))` 说明，修正跨会话回指到不同修订版的表述，并将 `§1` 交叉引用改为 `§2.1`。

---

## 完整 Unified Diff（Preamble – Section 2）

```diff
--- paper/smash.tex (original, Preamble through §2)
+++ paper/v1/smash_review_v1.tex (v1, Preamble through §2)
@@ -1,4 +1,5 @@
-\pdfoutput=1
+\def\reviewdraft{}
+\ifdefined\XeTeXrevision\else\pdfoutput=1\fi
 \ifdefined\reviewdraft
   \def\smashlayoutopt{onecolumn}
 \else
@@ -10,18 +11,13 @@
 \emergencystretch=1.8em
 \usepackage[expansion=false]{microtype}
 \usepackage{graphicx}
+\graphicspath{{../}}
 \usepackage{booktabs}
 \usepackage{array}
 \usepackage{amsmath,amssymb,amsthm}
 \usepackage{mathtools}
 \usepackage[hidelinks]{hyperref}
-\usepackage[table]{xcolor}
-\definecolor{tblhead}{HTML}{E8F0F4}
-\definecolor{tblband}{HTML}{F7F9FB}
-\definecolor{tblhi}{HTML}{E6F3F1}
-\definecolor{tblsub}{HTML}{F0F4F8}
-\newcommand{\bandedtable}{\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\renewcommand{\arraystretch}{1.12}}
-\newcommand{\bandedcompact}{\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\renewcommand{\arraystretch}{1.06}}
+\usepackage{xcolor}
 \usepackage[numbers,sort&compress]{natbib}
 \ifdefined\reviewdraft
   \usepackage[mathlines]{lineno}
@@ -84,7 +80,7 @@
   \newcommand{\authorblock}{Anonymous Authors\\[4pt]{\small Code, proofs, and artifacts: \coderepo}}
 \else
   \newcommand{\coderepo}{\url{https://github.com/buildsense-ai/SMASH}}
-  \newcommand{\authorblock}{Yi Lin$^{1,*}$\quad Guanye Li$^{1,2,*}$\quad Hanyuan Zhu$^{1}$\quad Kuai Fang$^{1,\dagger}$\\[4pt]{\normalsize $^{1}$GauzMem\qquad $^{2}$Sun Yat-sen University}\\[4pt]{\small Code, proofs, and artifacts: \coderepo}}
+  \newcommand{\authorblock}{Yi Lin$^{1,*}$\quad Guanye Li$^{1,2,*}$\quad Hanyuan Zhu$^{1,\dagger}$\quad Kuai Fang$^{1}$\\[4pt]{\normalsize $^{1}$GauzMem\qquad $^{2}$Sun Yat-sen University}\\[4pt]{\small Code, proofs, and artifacts: \coderepo}}
 \fi
 
 \title{\textbf{SMASH: Structured Memory from Agent Session Hypergraphs}}
@@ -100,12 +96,9 @@
 % ABSTRACT
 % ============================================================================
 \begin{abstract}
-Safe experience reuse asks two questions over unmodified logs ($\Mgraph_0$): which prerequisites from a past run need checking, and which have since been invalidated?
-\sysname\ (\textbf{S}tructured \textbf{M}emory from \textbf{A}gent \textbf{S}ession \textbf{H}ypergraphs) reduces both to two source-anchored operations: \emph{backward} traversal along model-free execution hyperedges ($\Egraph$) recovers pre-compaction preconditions while isolating parallel siblings, and \emph{forward} closure enforcement along dependency links ($\Dgraph$) withholds invalidated conclusions and blocks dependent writes (with a silent-by-default branch checking unresolved premises).
-
-On unmodified public benchmarks, $\Cl_T(S)$ reaches \textbf{88.45\%} on 100-episode \texttt{MEME v1.1} vs.\ 50.73\% for a row-level store over identical extracted records; $\Dgraph$ indexing lifts \texttt{STALE} supersession to \textbf{75.67\%} vs.\ 40.00\% same-backbone FTS5; a 1-hop tool-transition index ($F_\Egraph$, degenerate $\Egraph$; \sysname-Exec) reaches \textbf{89.5\%/80.6\%} task/scenario completion on uncompressed \texttt{AppWorld} \texttt{Test-Challenge}; and zero-embedding $\Dgraph_{\text{det}}{+}\Mgraph_0$ was evaluated against same-backbone 4-round iterative Dense RAG on \texttt{LongMemEval-M} (\textbf{84.17\%} vs.\ 80.00\%, at \textbf{$1.49\times$ lower} steady-state and \textbf{$5.7\times$ lower} single-query cost) and held-out \texttt{LoCoMo-Plus} (\textbf{78.12\%} vs.\ 73.68\%, $1.06\times$ lower cost).
-On simulated compacted sessions scored by official \texttt{SWE-ContextBench Lite} \texttt{git diff}s, $\Egraph$ backtracking beats 0-turn static graphs (\textbf{$+9.32$\,pp} on \texttt{Compacted-SWE}; \textbf{47.39\%} on \texttt{Repo-Compacted-SWE}), within 0.32\,pp of 2-round FTS5 in 0 turns.
-In fault-injection litmus tests of replanning and $(\Mgraph_0,\Egraph,\Dgraph)$ coupling, task-scoped $W^*_T$ cuts \texttt{SMASH-Conformance} unsafe writes to \textbf{11/48--14/48} under frozen slot extraction (\textbf{0/48} on gold edges) and reaches \textbf{88/96} conformance with zero unsafe writes on simulated \texttt{Diary-Compacted-Guard}.
+Large language model (LLM) agents rely on past experience to guide present decisions, yet retrieving relevant memories alone neither recovers unstated conditions behind prior decisions nor prevents partial execution when those conditions change. We introduce \sysname\ (\textbf{S}tructured \textbf{M}emory from \textbf{A}gent \textbf{S}ession \textbf{H}ypergraphs), which layers intra-session execution hyperedges and cross-session dependency links directly above unmodified session logs without external embeddings. Within sessions, \sysname\ traces invocation hyperedges backward across compaction checkpoints to recover decision-relevant observations while excluding parallel tool calls. Across sessions, \sysname\ distinguishes read-time disclosure from task-scoped write authorization, withholding unsupported conclusions and blocking writes linked to invalidated procedures regardless of tool-call order---a guarantee mechanized in Lean~4 under fixed dependencies and call attribution.
+
+Evaluated across unmodified public benchmarks, simulated compacted coding sessions, and controlled fault-injection tests, \sysname\ improves both context recovery and execution safety. On simulated compacted code-localization sessions (\texttt{Repo-Compacted-SWE}), execution-hyperedge traversal improves localization F1 by 12.56 percentage points over a checkpointed dataflow graph (47.39\% vs.\ 34.83\%), while zero-embedding cross-session search achieves comparable accuracy to 4-round Iterative Dense RAG at lower cost on \texttt{LongMemEval-M} (5.7$\times$ single-query savings). On \texttt{MEME v1.1}, dependency-closure enforcement raises accuracy from 50.73\% to 88.45\%. In controlled replanning tests, task-scoped guarding cuts unsafe writes from 25/48 to 0/48 with gold dependencies (11--14/48 under automated extraction), and the coupled system reaches 91.7\% conformance (88/96) with zero unsafe writes on simulated \texttt{Diary-Compacted-Guard}.
 \end{abstract}
 
 % ============================================================================
@@ -114,10 +107,52 @@
 \section{Introduction}
 \label{sec:intro}
 
-Consider an operations agent asked to restore database \texttt{inventory-db-us} to its latest healthy snapshot.
-Searching work history surfaces a diary note recording that \texttt{restore\_snapshot} previously succeeded on \texttt{inventory-db-us}.
-Acting on that note directly, however, is premature: earlier in that past session---possibly before context compaction replaced older turns with a summary---a \texttt{describe\_cluster(inventory-db-us)} tool return reported \texttt{WAL archiving: frozen on replica-b}, a warning that shares almost no wording with ``restore snapshot.''
-Finding a record that \emph{``this worked last time''} is therefore only half of reusing experience; before retrying the operation, the agent still needs to ask: \emph{what prerequisites from that earlier run need checking, and according to subsequent records, which have already been invalidated and which still need to be re-confirmed before execution?}
+A fundamental aspect of intelligence is the ability to draw on past experience to guide present decisions.
+Large language model (LLM) agents accumulate such experience through sustained interactions with users, tools, and external environments \citep{Yao2023,Park2023,Packer2023,Wang2024}.
+As interaction histories grow across sessions, a central challenge is determining which past experiences remain applicable to a current task \citep{Wu2025,Tavakoli2026,He2026}.
+A summary may omit a condition that made an earlier action appropriate \citep{Bao2026,Xiao2026}, while subsequent interactions may alter or invalidate that condition \citep{Chao2026,Jung2026,Shen2026}.
+Reliable experience reuse therefore requires agents to recover the conditions behind a prior decision and to constrain subsequent actions when those conditions no longer hold.
+
+Existing approaches to agent memory primarily organize and retrieve experience through textual content and semantic or temporal associations, addressing only part of what reliable reuse demands.
+Experience-distillation methods and skill libraries consolidate past interactions into reusable abstractions \citep{Shinn2023,Zhao2024,Wang2025a,Liang2026,Tang2026,Si2026}, but may omit critical conditions embedded in tool responses.
+Retrieval-augmented generation and graph-based memory expand access to historical evidence \citep{Edge2024,Gutierrez2025,Xu2025,Yan2025,Latimer2025}, while recent execution-provenance approaches further exploit resource access and explicit value reuse across tool calls \citep{Wang2026a}.
+However, an observation may inform a decision without appearing in subsequent tool arguments, and retrieving nearby turns can pull in unrelated calls issued in parallel.
+Retrieving relevant evidence also leaves open its continued validity: temporal and soft-revocation mechanisms can update individual records while leaving dependent procedures accessible \citep{Rasmussen2025,Shen2026}.
+Although dependency-aware systems track justifications across stored verdicts and plans \citep{Doyle1979,Wang2026b,Chen2026}, checking individual actions in isolation may still allow an agent to partially execute a procedure whose prerequisites have failed.
+
+Our key observation is that the structure inherent in agent interactions provides a basis for both recovering past decision contexts and constraining subsequent actions.
+Each model invocation naturally defines a directed hyperedge connecting the observations available to the model with the outputs generated together, while compaction checkpoints link summaries back to earlier turns.
+These relationships can be recovered without additional model calls from unmodified session logs that preserve invocation boundaries and prompt contents, even when inputs and outputs share little textual similarity.
+Across sessions, explicit or extracted dependencies anchored to those same logs further determine how subsequent changes affect the applicability of recorded observations, conclusions, and procedures.
+Crucially, a record may remain valid for inspection while no longer providing sufficient justification for an action within the current task.
+
+Building on this insight, we introduce \sysname\ (\textbf{S}tructured \textbf{M}emory from \textbf{A}gent \textbf{S}ession \textbf{H}ypergraphs), which organizes unmodified session logs through intra-session execution hyperedges and cross-session dependency links.
+Within sessions, \sysname\ traverses execution hyperedges backward across compaction checkpoints to recover decision-relevant observations, isolate parallel tool calls, and selectively verify candidate evidence against original records.
+Across sessions, \sysname\ propagates invalidations through recorded dependencies, withholding unsupported conclusions at read time and blocking writes associated with invalidated procedures throughout task execution.
+Section~\ref{sec:running_example} illustrates these mechanisms through a database recovery scenario (Figure~\ref{fig:overview}).
+
+\paragraph{Contributions.}
+In this work, we advance structural agent memory across representation, recovery, and enforcement through three contributions:
+\begin{enumerate}
+    \item \textbf{Session hypergraph representation (\S\ref{sec:problem}, \S\ref{sec:arch_index}, \S\ref{sec:eval_index}).} We formalize a source-anchored representation that preserves model invocation boundaries, compaction checkpoints, and cross-session dependencies over immutable session logs. Its execution structure and deterministic routing indices are constructed mechanically without model or embedding calls.
+    \item \textbf{Compaction-resilient decision-context recovery (\S\ref{sec:arch_retrieve}, \S\ref{sec:eval_exec}).} We demonstrate that tracing model-call hyperedges backward recovers decision-relevant evidence without relying on argument overlap, isolating parallel siblings across compaction checkpoints and improving localization F1 by 12.56 percentage points over a checkpointed call-and-file dataflow graph on simulated compacted coding sessions (\texttt{Repo-Compacted-SWE}: 47.39\% vs.\ 34.83\%).
+    \item \textbf{Dependency-aware enforcement (\S\ref{sec:arch_inject}, \S\ref{sec:eval_inject}, Appendix~\ref{app:formal}).} We distinguish read-time memory disclosure from task-scoped write authorization and formally establish order-independent write protection in Lean~4 \citep{deMoura2021} under fixed dependencies and call attribution. Dependency-closure enforcement raises \texttt{MEME v1.1} accuracy from 50.73\% to 88.45\% \citep{Jung2026}; in controlled replanning tests, task-scoped guarding cuts unsafe writes from 25/48 to 0/48 with gold dependencies and leaves 11--14/48 under frozen automated extraction.
+\end{enumerate}
+
+% ============================================================================
+% SECTION 2: THE SESSION HYPERGRAPH MODEL
+% ============================================================================
+\section{The Session Hypergraph Model \texorpdfstring{$\Hgraph = (\Mgraph_0, \Egraph, \Dgraph)$}{H = (M0, E, D)}}
+\label{sec:problem}
+
+\subsection{Motivating Example: Database Recovery Under Missing Context and Stale Support}
+\label{sec:running_example}
+
+Before formalizing \sysname's hypergraph model, we ground both context recovery and dependency enforcement in a concrete database recovery scenario (Figure~\ref{fig:overview}).
+Suppose an operations agent is asked to restore database \texttt{inventory-db-us} to its latest healthy snapshot.
+In an earlier session, the agent inspected the cluster, received a tool warning (\texttt{WAL archiving: frozen}) alongside other prompt context, emitted a batch of tool calls, and recorded a diary entry $d$ noting ``restore worked,'' together with a restore runbook ($e_1$) requiring a replication-lag check ($e_4$) and a snapshot reference ($e_2$ \texttt{snap-0815}, later corrected by $e_3$ \texttt{snap-1029}).
+Later, the backing log record of the lag check ($e_5$) was revoked.
+Relying on the diary entry alone now fails along two lanes:
 
 \begin{figure*}[!t]
 \centering
@@ -126,43 +161,11 @@
 \label{fig:overview}
 \end{figure*}
 
-Those two parts of the decision place coupled demands on memory.
-To surface prerequisites worth checking, we treat messages, tool calls, and tool returns in a session log as nodes: one model call connects the set of records visible in its prompt window to the batch of outputs it emits together, forming a directed \emph{execution hyperedge}.
-For instance, if the model reads the frozen-replica warning and issues two tool calls in parallel, tracing backward from either call recovers that visible warning, whereas the simultaneously emitted sibling call belongs to the same output batch rather than its inputs---illustrating why taking a fixed window of preceding log lines can pull in unrelated sibling actions.
-When a retrieved diary note links back to the raw output that motivated it, backward traversal separates what was \emph{visible at call time} from what remains \emph{traceable after compaction}: following an invocation hyperedge answers what that model call actually saw in its prompt window, and when that window contains a compaction summary, continuing along the checkpoint reference answers which earlier raw records that summary covered (while cross-session revision links trace how later sessions modified an earlier plan).
-Determining from subsequent records which prerequisites have already been invalidated---and stopping blind reuse when they fail---cannot rely on record-by-record filtering \citep{doyle1979tms,rasmussen2025zep,revoked2026authoritative}: dropping only a revoked or superseded check still delivers dependent runbooks into context and permits side-effecting tool calls whose recorded support has failed.
-
-Existing agent-memory and graph-retrieval systems address parts of this pipeline without coupling raw-log execution provenance to fail-closed boundary checks.
-Experience-distillation methods retrieve observations and high-level reflections \citep{park2023generative,shinn2023reflexion}, retain successful trajectories and insights for similar tasks \citep{zhao2024expel}, or link and rewrite notes at write time as new observations arrive \citep{xu2025amem}; skill libraries go further, inducing reusable skills from trajectories \citep{wang2023voyager,wang2025awm} and connecting them at scale through typed \texttt{similar\_to}, \texttt{compose\_with}, and \texttt{depend\_on} relations \citep{liang2026skillnet}, or co-evolving them with a persistent experience wiki or through self-play \citep{tang2026wikiskill,si2026ctx2skill}.
-Such distilled units record \emph{what} worked, but once abstracted away from the run that produced them they can omit low-salience preconditions buried in raw tool returns, and skill-level dependencies (e.g., environment setup before an API call) do not record which observed state a past success relied on or which later record invalidated it.
-At query time, text-derived association graphs propagate relevance across passages \citep{gutierrez2025hipporag2}, retrieval agents plan iterative searches over raw sessions \citep{yan2025gam}, and multi-channel frameworks combine graph recall with lexical and dense retrieval \citep{latimer2025hindsight}; yet text-level links neither preserve per-call prompt visibility across compaction nor withhold coupled conclusions and tool writes together when a shared prerequisite fails.
-
-We present \sysname\ (Figure~\ref{fig:overview}), which reduces safe experience reuse to \textbf{two symmetric operations over one raw-log-anchored session hypergraph} $\Hgraph = (\Mgraph_0, \Egraph, \Dgraph)$ built strictly above unmodified logs $\Mgraph_0$: (i)~\emph{backward precondition recovery} along \$0 intra-session execution hyperedges and compaction checkpoints ($\Egraph$), and (ii)~\emph{forward fail-closed closure withholding} along cross-session dependency links in $\Dgraph$ (above its hierarchical routing index), both pinned into $\Mgraph_0$ via immutable byte-span anchors.
-Higher-level memory views---such as Diary entries, contracted projections, or hypotheses---summarize contiguous execution \emph{subgraphs} rather than isolated chunks: pairing intent and action anchors (\texttt{query}/\texttt{message} and structured \texttt{tool\_call}) within an execution hyperedge lifts directly to a \emph{whole-node link} that carries along unqueried pre-compaction \texttt{tool\_result} preconditions and propagates cross-session invalidations.
-During its ReAct loop \citep{yao2023react}, the main agent routes through structural views to read raw session spans on demand without external embeddings, waking an isolated, silent-by-default verification branch only on unverified premises or high-risk writes; deterministic boundary checks then verify source provenance and withhold invalidated dependency closures and dependent tool writes together.
-
-\paragraph{Contributions.}
-Matching this thesis, we make three contributions---a raw-log-anchored hypergraph representation and the backward and forward operations over it:
-\begin{enumerate}
-    \item \textbf{A raw-log-anchored session-hypergraph representation ($\Hgraph = (\Mgraph_0, \Egraph, \Dgraph)$; \S\ref{sec:problem}, \S\ref{sec:arch_index}, \S\ref{sec:eval_index}, \S\ref{sec:eval_scale}--\S\ref{sec:eval_cost}).} We layer \$0 intra-session multi-input, multi-output execution hyperedges and compaction checkpoints ($\Egraph$) together with cross-session hierarchical routing indices ($\Dgraph_{\text{det}}$) and revision/prerequisite links ($\Dgraph$) strictly above unmodified logs $\Mgraph_0$. Observational audits establish multi-call and compaction prevalence in wild coding logs; controlled ablations show that write-time chat filtering and unconstrained pairwise model linking discard critical details whereas single-record slot extraction with chronological joins recovers unmarked revisions; and zero-embedding $\Dgraph_{\text{det}} + \Mgraph_0$ search achieves comparable observed accuracy to same-backbone paid-embedding RAG on conversational/cognitive QA \citep{wu2025longmemeval,locomoplus2026,maharana2024locomo}, positive inline-\texttt{L1} gains (and folded \texttt{10M} comparability) against multi-step $\Mgraph_0$-FTS5 across $10^5$--$10^7$-token \texttt{BEAM} dialogues \citep{tavakoli2026beam}, and comparable overall reward to full-window \texttt{Official ICL} (while outperforming \texttt{Stateless}) on \texttt{CL-Bench} continual learning \citep{asawa2026clbench}.
-    \item \textbf{Backward precondition recovery along intra-session execution hyperedges (\S\ref{sec:arch_retrieve}, \S\ref{sec:eval_exec}).} Tracing backward from source anchors across multi-way invocation hyperedges and compaction checkpoints ($\Egraph$) recovers pre-compaction tool-result preconditions while isolating parallel sibling outputs: on simulated compacted sessions scored against official \texttt{SWE-ContextBench Lite} \texttt{git diff}s, $\Egraph$ backtracking beats 0-turn static graphs and reaches comparable observed F1 to active 2-round FTS5 in 0 search turns, while its degenerate one-hop tool-transition projection ($F_\Egraph$, paired with concise contrastive branch notes) improves uncompressed \texttt{AppWorld} completion without donor-trajectory over-imitation.
-    \item \textbf{Forward closure enforcement and tool-boundary guards along cross-session dependencies (\S\ref{sec:arch_inject}, \S\ref{sec:eval_scale}--\S\ref{sec:eval_inject}).} Propagating invalidations forward along $\Dgraph$ dependency and supersession links---paired with a silent-by-default branch for unverified premises---withholds coupled conclusions together at context delivery ($W^{\uparrow}_T$) and blocks dependent side-effecting writes at the tool boundary ($W^*_T \supseteq W^{\uparrow}_T$) while keeping intact shared prerequisites readable; core hypergraph, closure, and guard invariants are mechanized in Lean~4 \citep{demoura2021lean4} and verified for exact parity across Lean~4, Python, and Go (Appendix~\ref{app:formal}).
-\end{enumerate}
-
-% ============================================================================
-% SECTION 2: THE SESSION HYPERGRAPH MODEL
-% ============================================================================
-\section{The Session Hypergraph Model \texorpdfstring{$\Hgraph = (\Mgraph_0, \Egraph, \Dgraph)$}{H = (M0, E, D)}}
-\label{sec:problem}
-
-\subsection{Motivating Example: Two Structural Gaps in Experience Reuse}
-\label{sec:running_example}
-
-Returning to the \texttt{inventory-db-us} restore decision from \S\ref{sec:intro} (\emph{``restore \texttt{inventory-db-us} to its latest healthy snapshot''}), Figure~\ref{fig:overview} makes explicit the two structural gaps that motivate our formal model:
 \begin{itemize}
-    \item \textbf{Missing preconditions hidden in execution history (Figure~\ref{fig:overview}a):} Content search retrieves a diary note stating that \texttt{restore\_snapshot} previously succeeded on \texttt{inventory-db-us}, yet misses an earlier \texttt{describe\_cluster(inventory-db-us)} tool return (\texttt{WAL archiving: frozen on replica-b}) that shares almost no wording with the restore request. Because the diary note links back to the exact raw output that motivated it, tracing backward to the model call that emitted that output exposes the tool returns visible in its prompt window---recovering the frozen-replica warning while ignoring unrelated parallel tool calls issued in the same turn.
-    \item \textbf{Partial delivery when an underlying prerequisite becomes invalid (Figure~\ref{fig:overview}b):} Suppose search surfaces a group of coupled records---a restore runbook that requires a replication-lag check, alongside an older snapshot ID superseded by a newer one---after the backing source of the prerequisite check has been revoked or altered. Filtering records individually drops only the invalidated check and still delivers the runbook and snapshot IDs into context, prompting the agent to restore without verifying replication lag. Preventing such partial context requires withholding the entire group of dependent records together.
+    \item \textbf{Discovery lane (Figure~\ref{fig:overview}a):} Content search for ``restore \texttt{inventory-db-us}'' matches diary entry $d$, but misses the earlier \texttt{WAL archiving: frozen} output because it shares almost no wording with the query. Following $d$'s \texttt{source\_anchor} to the pinned output $o \in \mathsf{Out}(m)$ enters the producing execution hyperedge $h_m=(\mathsf{Vis}(m)\to\mathsf{Out}(m))$ in $\Egraph$. Tracing backward recovers the visible precondition $r \in \mathsf{Vis}(m)$ while excluding parallel sibling outputs $o' \in \mathsf{Out}(m)$ from the same turn and unrelated prompt history, and the branch check returns a $\mathsf{Visible}_T$-verified quote to the main agent.
+    \item \textbf{Enforcement lane (Figure~\ref{fig:overview}b):} Even when retrieval surfaces the coupled records---runbook $e_1$ requiring \texttt{check\_lag} ($e_4$) alongside corrected snapshot records ($e_2 \xleftarrow{\mathsf{corr}} e_3$)---read-time reproof detects that $e_4$ fails $\mathsf{Visible}_T$ because its backing source $e_5$ was revoked. Dropping $e_4$ individually would still leave $e_1$ in context; instead, \sysname\ withholds the entire mandatory closure $\Cl_T(S)$ across disclosure and count gates ($W^{\uparrow}_T$) as well as sibling cross-track candidates, and the task-scoped write guard ($W^*_T$) blocks dependent write calls regardless of execution order.
 \end{itemize}
+Together, these two failure lanes motivate a memory structure that preserves both intra-session invocation boundaries and cross-session dependency links over unmodified logs, which we formalize next.
 
 \subsection{Formal Representation}
 \label{sec:cost_frame}
@@ -172,7 +175,7 @@
 
 \begin{definition}[Append-Only Raw Session Log $\Mgraph_0$]
 \label{def:m0}
-$\Mgraph_0$ is an append-only sequence of canonical message and tool records extracted mechanically from raw session logs at \$0 write-time model cost (after standard idempotent secret redaction). Every derived node or edge in $\Hgraph$ carries an immutable source anchor $\alpha = (\mathsf{doc\_id}, [b_{\text{start}}, b_{\text{end}}), \mathsf{sha256})$ pointing to its exact byte span in $\Mgraph_0$. Derived views never overwrite $\Mgraph_0$ or replace raw text as ground truth.
+$\Mgraph_0$ is an append-only sequence of canonical message and tool records extracted mechanically from raw session logs at \$0 write-time model cost (after standard idempotent secret redaction). Every derived node or edge in $\Hgraph$ carries an immutable source anchor $\alpha = (\mathsf{doc\_id}, [b_{\text{start}}, b_{\text{end}}), \mathsf{sha256})$ pointing to its exact byte span in $\Mgraph_0$. Derived views never overwrite $\Mgraph_0$ or replace raw text as the authoritative source record.
 \end{definition}
 
 \begin{definition}[Intra-Session Execution Hypergraph $\Egraph$ and Compaction Checkpoints]
@@ -180,11 +183,11 @@
 Within a session, $\Egraph = (V_\Egraph, H_\Egraph, F_\Egraph, C_\Egraph)$ is a model-free directed hypergraph:
 \begin{itemize}
     \item \textbf{Vertices ($V_\Egraph$):} immutable user/assistant messages, tool calls, tool returns, tool schemas, and compaction checkpoints, each carrying an $\Mgraph_0$ source anchor $\alpha$ linking $\Dgraph$ entries and read receipts to $v \in V_\Egraph$.
-    \item \textbf{Invocation hyperedges ($H_\Egraph$):} each ReAct model call $m$ induces $h_m = (\mathsf{Vis}(m) \to \mathsf{Out}(m)) \in H_\Egraph$ from the exact prompt-visible set $\mathsf{Vis}(m) \subseteq V_\Egraph$ to the non-empty batch of co-emitted outputs $\mathsf{Out}(m) \subseteq V_\Egraph$.
+    \item \textbf{Invocation hyperedges ($H_\Egraph$):} each logged model invocation $m$ induces $h_m = (\mathsf{Vis}(m) \to \mathsf{Out}(m)) \in H_\Egraph$ from the exact prompt-visible set $\mathsf{Vis}(m) \subseteq V_\Egraph$ to the non-empty batch of co-emitted outputs $\mathsf{Out}(m) \subseteq V_\Egraph$.
     \item \textbf{Tool-return links ($F_\Egraph$):} each paired tool call $c \in \mathsf{Out}(m)$ links $1{:}1$ to its return $r_c \in V_\Egraph$ via $(c \to r_c) \in F_\Egraph$.
     \item \textbf{Compaction ancestry ($C_\Egraph$):} each compaction checkpoint $\mathsf{cp} \in V_\Egraph$ records its summary span, covered-subgraph digest, and frontier links $(f \to \mathsf{cp}) \in C_\Egraph$ so post-compaction calls $m'$ see only the summary in $\mathsf{Vis}(m')$ while traversal along $C_\Egraph$ re-enters pre-compaction turns without summary loss.
 \end{itemize}
-Every vertex carries an append-only ordinal $\mathsf{pos}(v)$ with unique output ownership and strict causal ordering---$\mathsf{pos}(v) < \mathsf{emitPos}(m) = \mathsf{pos}(o)$ for $v \in \mathsf{Vis}(m), o \in \mathsf{Out}(m)$, $\mathsf{pos}(c) < \mathsf{pos}(r_c)$, and $\mathsf{pos}(f) < \mathsf{pos}(\mathsf{cp})$---implying acyclicity and parallel-sibling non-visibility $o' \notin \mathsf{Vis}(m)$ (\path{formal/SmashFormal/Hypergraph.lean}).
+Every vertex carries an append-only step ordinal $\mathsf{pos}(v)$ with unique output ownership and strict causal ordering---$\mathsf{pos}(v) < \mathsf{emitPos}(m) = \mathsf{pos}(o)$ for $v \in \mathsf{Vis}(m), o \in \mathsf{Out}(m)$, $\mathsf{pos}(c) < \mathsf{pos}(r_c)$, and $\mathsf{pos}(f) < \mathsf{pos}(\mathsf{cp})$---implying acyclicity and parallel-sibling non-visibility $o' \notin \mathsf{Vis}(m)$ (\path{formal/SmashFormal/Hypergraph.lean}).
 \end{definition}
 
 \noindent\textbf{Remark (Incidence-graph encoding and relational storage).}
@@ -192,10 +195,10 @@
 
 \begin{definition}[Cross-Session Dependency Graph $\Dgraph$ and Mandatory Closure $\Cl_T(S)$]
 \label{def:closure}
-$\Dgraph = (V_\Dgraph, E_\Dgraph)$ encompasses both a chronological hierarchical session index---the \textbf{Diary} (\texttt{L2} session overviews $\to$ \texttt{L1} episode entries)---and atomic state, rule, or hypothesis records (latest-state \emph{pins}, single-record \texttt{slot-edges} claims, and post-episode hypotheses), each carrying a stable entity or topic identifier $\mathsf{eid}$ and an $\Mgraph_0$ source anchor (with model-generated summaries marked \texttt{draft}), connected by typed directed edges and scannable across sessions by keyword or tag at query time.
-Diary entries---including the ``diary note'' of \S\ref{sec:intro}, which is one \texttt{L1} entry---serve only as routing entry points: they indicate \emph{where} relevant experience lies, never \emph{what} holds, and any conclusion drawn from them is resolved through their source anchors into $\Mgraph_0$ (and, for tool records, into $\Egraph$) before use.
+$\Dgraph = (V_\Dgraph, E_\Dgraph)$ encompasses both a chronological hierarchical session index---the \textbf{Diary} (\texttt{L2} session overviews $\to$ \texttt{L1} episode entries)---and atomic state, rule, or hypothesis records (latest-state \emph{pins}, single-record \texttt{slot-edges} claims, and post-episode hypotheses), each identified by a pinned revision coordinate $(\mathsf{doc}(u), \mathsf{rev}(u), \mathsf{eid}(u))$ (document container, revision, and stable entity or topic identifier) and an $\Mgraph_0$ source anchor (with model-generated summaries marked \texttt{draft}), connected by typed directed edges and scannable across sessions by keyword or tag at query time.
+Diary entries---including the ``diary note'' of \S\ref{sec:running_example}, which is one \texttt{L1} entry---serve only as routing entry points: they indicate \emph{where} relevant experience lies, never \emph{what} holds, and any conclusion drawn from them is resolved through their source anchors into $\Mgraph_0$ (and, for tool records, into $\Egraph$) before use.
 Edges partition into mandatory-disclosure relations $L_{\mathsf{mand}} = L_{\mathsf{req}} \cup L_{\mathsf{corr}} \cup L_{\mathsf{supp}}$ (\texttt{requires}, \texttt{corrects}, \texttt{supplements}) and weak exploratory links $L_{\mathsf{weak}}$ (\texttt{continues}, \texttt{related}).
-Unlike the multi-way execution hyperedges $h_m$ in $\Egraph$, edges in $E_\Dgraph$ are pairwise directed links whose \emph{mandatory-disclosure closure} $\Cl_T(S) = (V^*, E^*)$ is delivered or withheld as an indivisible set: under snapshot $T$ and seed set $S \subseteq V_\Dgraph$, $\Cl_T(S)$ is the minimal subgraph containing $S$ closed under outgoing prerequisite links $(u \req v) \in L_{\mathsf{req}}$ from pinned revisions in $V^*$, incident bidirectional links in $L_{\mathsf{corr}} \cup L_{\mathsf{supp}}$ recorded in pinned revisions, and incoming links $(w \xrightarrow{\tau} u')$ ($\tau \in \{\mathsf{corr}, \mathsf{supp}\}$) from \emph{active current-head revisions} under $T$ targeting the same document-scoped identifier $(\mathsf{doc}(u'), \mathsf{eid}(u')) = (\mathsf{doc}(u), \mathsf{eid}(u))$ (excluding $L_{\mathsf{weak}}$).
+Unlike the multi-way execution hyperedges $h_m$ in $\Egraph$, edges in $E_\Dgraph$ are pairwise directed links whose \emph{mandatory-disclosure closure} $\Cl_T(S) = (V^*, E^*)$ is delivered or withheld as an indivisible set: under snapshot $T$ and seed set $S \subseteq V_\Dgraph$, $\Cl_T(S)$ is the minimal subgraph containing $S$ closed under outgoing prerequisite links $(u \req v) \in L_{\mathsf{req}}$ from pinned revisions in $V^*$, incident bidirectional links in $L_{\mathsf{corr}} \cup L_{\mathsf{supp}}$ recorded in pinned revisions, and incoming links $(w \xrightarrow{\tau} u')$ ($\tau \in \{\mathsf{corr}, \mathsf{supp}\}$) from \emph{active current-head revisions} $w$ in any document under $T$ targeting the same document-scoped identifier $(\mathsf{doc}(u'), \mathsf{eid}(u')) = (\mathsf{doc}(u), \mathsf{eid}(u))$ at any pinned target revision (excluding $L_{\mathsf{weak}}$).
 \end{definition}
 
 \paragraph{Cross-layer subgraph lifting across Diary and higher-level views.}
@@ -204,20 +207,16 @@
 \begin{table*}[!t]
 \centering
 \footnotesize
-\bandedtable
-\setlength{\tabcolsep}{3.6pt}
+\setlength{\tabcolsep}{4pt}
 \caption{\textbf{Layers and Structural Relations of $\Hgraph = (\Mgraph_0, \Egraph, \Dgraph)$.} Multi-way execution hyperedges reside in $\Egraph$, cross-session indices and dependency edges reside in $\Dgraph$, and all derived records link back to immutable spans in $\Mgraph_0$.}
 \label{tab:link_kinds}
-\begin{tabular}{L{3.0cm}L{2.45cm}L{1.85cm}L{3.95cm}L{3.95cm}}
+\begin{tabular}{@{}L{3.1cm}L{2.5cm}L{1.9cm}L{4.0cm}L{4.0cm}@{}}
 \toprule
-\rowcolor{tblhead}
 \textbf{Structural Component} & \textbf{Construction} & \textbf{Scope} & \textbf{Search \& Traversal Role} & \textbf{Verification \& Guard Role} \\
 \midrule
 Raw session log ($\Mgraph_0$) & Mechanical (\$0 LLM) & Per-turn span & Lexical FTS5 search \& turn-atomic \texttt{ReadReceipt} paging & Read-time SHA-256 \& span visibility check ($\mathsf{Visible}_T$) \\
-\rowcolor{tblband}
 Execution hyperedge $h_m$ \& checkpoint ($\Egraph$) & Mechanical (\$0 LLM) & Intra-session (across compactions) & Backward trace $\mathsf{Out}(m){\to}\mathsf{Vis}(m)$ \& \texttt{last\_message\_ref}; isolates parallel siblings & Separates compressed prompt summary from true causal ancestry \\
 Hierarchical index \& latest-state pins ($\Dgraph$) & Deterministic or per-batch \texttt{draft} & Cross-session (\texttt{L2}/\texttt{L1}) & Initial overview ($\le$96\,kB inline \texttt{L1}, folded above 96\,kB) + branch entry points & Ancestor visibility check; summaries never replace raw text \\
-\rowcolor{tblband}
 Mandatory dependency edges ($L_{\mathsf{req}}, L_{\mathsf{corr}}, L_{\mathsf{supp}}$) & Declared or structured \texttt{slot-edges} & Cross-session (bidirectional) & Transitive closure $\Cl_T(S)$ \& $O(1)$ latest-state consolidation & Group withhold gate ($W^{\uparrow}_T$) \& task-scoped write guard ($W^*_T$) \\
 \bottomrule
 \end{tabular}
```
