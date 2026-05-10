# Architecture

## Design goals

- Epistemic discipline: every output sentence bound to a source span via citation IDs
- Contradiction-aware: when sources disagree, the system surfaces the disagreement rather than averaging
- Refusal as a first-class behaviour: when source coverage is below threshold, the system declines
- Provider-agnostic inference: works with any OpenAI-compatible endpoint (Together, Groq, OpenRouter)
- Reproducible runs: identical inputs produce identical agent state graphs (modulo retrieval freshness)

## System diagram

```mermaid
graph TD
    A[User Query] --> B[Planner Agent]
    B --> C{Decompose into<br/>sub-questions}
    C --> D[Retrieval Agent<br/>Tavily + Vector Store]
    D --> E[Source Pool<br/>50+ documents]
    E --> F[Synthesis Agent<br/>citation-bound output]
    F --> G[Verifier Agent<br/>contradiction check]
    G --> H{Coverage<br/>threshold met?}
    H -->|Yes| I[Final Report<br/>with citations]
    H -->|No| J[Refusal + gap analysis]
```

## Component breakdown

**Planner agent.** Decomposes the user query into sub-questions using a structured output schema (Pydantic). The decomposition is deterministic given a fixed temperature and seed — important for reproducibility audits.

**Retrieval agent.** For each sub-question: queries Tavily for web sources and the local ChromaDB vector store for any pre-indexed corpus. Deduplicates by URL and content-hash. Returns a source pool of 30–80 documents per query, with snippets and metadata.

**Synthesis agent.** Generates the report sentence by sentence, with each sentence carrying a list of source IDs from the pool. Uses constrained decoding to enforce the citation schema — sentences without citations are rejected and regenerated.

**Verifier agent.** Cross-checks claims against their cited sources for entailment. Where two sources cited for the same claim disagree, surfaces the disagreement. Built on a small NLI model (DeBERTa-v3 fine-tuned on MultiNLI) for cost efficiency.

**Coverage thresholding.** Final gate before report emission. Computes per-claim citation density and per-section source diversity. Below threshold (configurable, default 70% claims with ≥2 independent sources), the system emits a refusal with a structured gap analysis.

**LangGraph state machine.** All four agents operate as nodes on a LangGraph state graph. State persistence enables mid-run inspection, partial replay, and audit-trail export.

## Key design decisions

- **LangGraph over LangChain agents.** State persistence and explicit node-level control are essential for the verifier agent to inspect the synthesis agent's intermediate state. LangChain's agent abstraction hides too much.
- **Sentence-level citations, not document-level.** Document-level citations are the LLM-RAG default and are functionally useless for verification — every output sentence needs its own evidence.
- **NLI-based verification, not LLM self-check.** LLMs asked to verify their own outputs are unreliable. A separate NLI model is cheaper, more reproducible, and harder to game.
- **Refusal as feature, not failure.** Most RAG systems hallucinate when retrieval is thin. Explicit refusal preserves trust and creates a recoverable error state.

## Open questions

- Source diversity scoring: counting unique URLs is a coarse proxy; a true diversity metric should consider source quality and viewpoint variance. Investigating embedding-based diversity scores.
- Streaming output: the citation-binding constraint makes token streaming awkward (citations are emitted at sentence boundaries, not token boundaries). Currently emits sentence-by-sentence; investigating partial-citation streaming.
- Cost efficiency: a single research query currently runs $0.03–$0.08 in inference. Evaluating prompt caching strategies to drop this by 60%+.
