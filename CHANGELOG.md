# Changelog

All notable changes to the Smart Knowledge Hub (智能导诊系统) will be documented in this file.

---

## [v1.5] — 2026-05-12

### Multi-Turn Conversation Support

Coordinated three capabilities enabling natural follow-up questioning in the hospital guidance system.

#### 1. LLM-Based Query Rewriting

- `src/core/conversation/query_rewriter.py` — Single LLM call combines ambiguity detection + rewriting + clarification
- `config/prompts/query_rewriting.txt` — Prompt instructing LLM to output `{"action": "use_as_is|rewrite|clarify", "text": "..."}`
- Reformulates context-dependent queries (e.g., "那增强呢？" → "MRI增强扫描多少钱？") before retrieval
- LLM failures degrade gracefully to using the original query

#### 2. Session Management with TTL

- `src/core/conversation/session_manager.py` — In-memory session store with configurable TTL
- `Session`: tracks turns, last_active timestamp, provides formatted history for rewriting and ChatMessage list for generation
- `ConversationManager`: thread-safe dict-based store + background daemon cleanup (60s interval)
- `config/settings.yaml`: `conversation.session_timeout_minutes: 2` — idle timeout before session expires

#### 3. Clarification on Ambiguous First Query

- When the first message contains referential terms with no context (e.g., "这个多少钱？"), LLM generates a clarifying question instead of guessing
- Follow-up hints in retrieval context guide user to specify examination type

#### 4. ConversationalRAG Orchestrator

- `src/core/conversation/orchestrator.py` — Single `chat(session_id, query)` entry point
- Wires: `ConversationManager → QueryRewriter → RAGGenerator`
- Each call: session lookup → ambiguity check → rewrite/clarify → retrieve → generate → store turn

#### 5. RAGGenerator History Integration

- `src/core/response/rag_generator.py` — `generate()` now accepts `conversation_history: list[ChatMessage] | None`
- History injected as alternating user/assistant messages before the final retrieval prompt
- `ChatMessage(role="assistant")` used for the first time in the codebase
- Fully backward compatible: history defaults to `None`

#### 6. Interactive Interfaces

- `src/observability/dashboard/pages/chat.py` — Streamlit chat page with session sidebar, source expanders, rewrite display
- `scripts/query.py --interactive` — CLI REPL with `/quit`, `/new`, `/help` commands

### Files Changed

| File | Change |
|------|--------|
| `src/core/conversation/__init__.py` | **New** — package exports |
| `src/core/conversation/session_manager.py` | **New** — Session, ConversationTurn, ConversationManager |
| `src/core/conversation/query_rewriter.py` | **New** — LLM-based query understanding |
| `src/core/conversation/orchestrator.py` | **New** — ConversationalRAG entry point |
| `config/prompts/query_rewriting.txt` | **New** — rewriting + clarification prompt |
| `src/observability/dashboard/pages/chat.py` | **New** — Streamlit chat UI |
| `src/core/settings.py` | Add ConversationSettings dataclass |
| `config/settings.yaml` | Add `conversation:` section |
| `src/core/response/rag_generator.py` | Add `conversation_history` parameter |
| `src/observability/dashboard/app.py` | Add chat page route |
| `scripts/query.py` | Add `--interactive` mode |

---

## [v1.3] — 2026-05-12

### Retrieval Quality Special — Hit@k + Faithfulness Recovery

Four coordinated improvements targeting the retrieval bottleneck identified in v1.2 analysis.

#### 1. Cross-Encoder Reranker (replaces LLM Reranker)

- `config/settings.yaml`: `reranker.provider: cross_encoder`, `model: BAAI/bge-reranker-base`
- Local execution, zero API cost, <100ms latency, deterministic scoring
- Chinese-optimized relevance model

#### 2. Chunk Size 800→300

- `config/settings.yaml`: `chunk_size: 300`, `chunk_overlap: 150`
- 493 chunks → 1,889 chunks (3.8× finer retrieval granularity)
- Each chunk is semantically more focused → less cross-topic noise

#### 3. Query Expansion

- `src/core/query_engine/query_processor.py`: Rule-based synonym substitution
- Medical synonym table (CT↔计算机体层, 价格↔费用↔多少钱, etc.)
- Original + expanded queries merged for broader recall

#### 4. Document Category Metadata

- `src/ingestion/pipeline.py`: `_classify_document()` injects `doc_category`
- 7 categories: nursing_manual, faq, pricing, equipment, expert_intro, culture, risk_consent
- Enables future pre-filtered retrieval (reduces cross-domain noise)

### v1.3 Results — Best Across All Versions

| Metric | v1.0 | v1.1 | v1.2 | **v1.3** |
|--------|------|------|------|----------|
| Faithfulness | 4.40 | 3.85 | 3.70 | **4.25** |
| Relevancy | 2.60 | 4.25 | 4.40 | **4.60** |
| Faith=5 count | 9/20 | 9/20 | 7/20 | **12/20** |
| Rel≤2 count | 15/20 | 0/20 | 0/20 | **0/20** |
| Index chunks | 493 | 493 | 493 | **1,889** |

Key insight: **Better retrieval closes the Faithfulness-Relevancy tradeoff.**
v1.3 achieves both the highest Relevancy (4.60) AND Faithfulness recovery (4.25, near v1.0's 4.40
which was achieved only by refusing to answer 60% of queries).

Results archived at: `test/results/v1.3_retrieval/`

### Files Changed

| File | Change |
|------|--------|
| `config/settings.yaml` | chunk_size=300, reranker=cross_encoder + model |
| `src/core/query_engine/query_processor.py` | Query expansion with synonym table |
| `src/core/query_engine/hybrid_search.py` | Multi-query merged retrieval |
| `src/ingestion/pipeline.py` | doc_category metadata injection |
| `src/core/types.py` | doc_category convention docs |

---

## [v1.2] — 2026-05-12

### P0 Improvements — Reranker + Judge Context Alignment

#### 2.1 LLM Reranker Enabled

**Problem**: v1.1 RRF fusion directly selects top-5 from 20 candidates without semantic re-ranking. Key chunks sometimes get buried at position 6-10.

**Fix**:
- `config/settings.yaml` — `reranker.provider: llm`, `retrieval.final_top_k: 20`
- `src/core/response/rag_generator.py` — Pipeline: `HybridSearch(20) → RerankerOrchestrator(20→5) → Generate`
- `config/prompts/rerank.txt` — Chinese-friendly medical rerank prompt with 0-10 scoring

**Impact**: Hit@2 0.70→0.75, MRR 0.590→0.628.

#### 2.3 Judge Context Consistency

**Problem**: v1.1 eval re-retrieved context for judge (separate from generation context). Different chunks → unfair faithfulness scoring.

**Fix**: `test/eval_generation.py` — `build_rag_answer()` now returns 3-tuple `(answer, sources, source_texts)`. Judge uses the SAME `source_texts` the LLM saw during generation.

#### 2.4 Chunk Citation

**Problem**: LLM added medical knowledge from training data without distinguishing it from KB facts.

**Fix**: Added citation rule to `_RAG_SYSTEM_PROMPT`: "每个关键事实后面标注来源片段编号 [片段N]". "如果你使用了自身训练数据的常识性补充，请注明'此为补充说明，非知识库内容'".

### v1.2 Evaluation Results

| Metric | v1.0 | v1.1 | v1.2 | v1.0→v1.2 |
|--------|------|------|------|-----------|
| MRR | 0.617 | 0.590 | **0.628** | +0.011 |
| Hit@2 | 0.60 | 0.70 | **0.75** | +0.15 |
| Hit@3 | 0.70 | 0.70 | **0.75** | +0.05 |
| Faithfulness | 4.40 | 3.85 | 3.70 | -0.70 |
| Relevancy | 2.60 | 4.25 | **4.40** | **+1.80** |

Key insight: **Faithfulness vs Relevancy is a fundamental RAG tradeoff**. v1.0 was faithful but useless (60% "can't answer"). v1.2 is useful but takes synthesis risks. Future improvements should focus on closing this gap via better retrieval (so LLM doesn't need to fill gaps).

Results archived at: `test/results/v1.2_reranker/`

### Files Changed

| File | Change |
|------|--------|
| `config/settings.yaml` | Enable reranker (llm), final_top_k=20 |
| `config/prompts/rerank.txt` | Chinese medical rerank scoring prompt |
| `src/core/response/rag_generator.py` | v1.2: Reranker pipeline + chunk citation |
| `test/eval_generation.py` | Judge context alignment (shared source_texts) |
| `test/__init__.py` | **New** — make test a package |
| `test/compare_versions.py` | **New** — multi-version comparison script |

---

## [v1.1] — 2026-05-12

### Round 1 Improvements — Retrieval & Generation Quality

#### 1. jieba Chinese Word Segmentation (1.2)

**Problem**: BM25 sparse retrieval used regex `[一-鿿]+` for tokenization, treating entire Chinese sentences as single tokens. Queries like "CT平扫多少钱" became `["ct", "平扫多少钱"]`, failing to match indexed docs containing "平扫" or "CT".

**Fix**:
- `src/ingestion/embedding/sparse_encoder.py` — replaced regex tokenizer with `jieba.lcut()`, with English/number protection via placeholder substitution
- `src/core/query_engine/query_processor.py` — same jieba upgrade for query-side keyword extraction
- `requirements.txt` / `pyproject.toml` — added `jieba>=0.42` dependency

**Impact**: BM25 sparse retrieval no longer returns empty; RRF fusion now combines both dense and sparse signals.

| Metric | v1.0 (regex) | v1.1 (jieba) |
|--------|-------------|--------------|
| Sparse empty rate | ~40% | 0% |
| RRF fusion participation | dense-only fallback | dense + sparse |

---

#### 2. RAG Prompt Upgrade (1.1)

**Problem**: v1.0 generation prompt was too simple — `"请根据以下知识库内容回答用户问题"` with no instruction to synthesize from multiple chunks. LLM answered "无法回答" (can't answer) for 60% of queries even when retrieval Hit@5=1.0.

**Fix**:
- **New file**: `src/core/response/rag_generator.py` — dedicated RAG generation module with:
  - **System prompt** that instructs: active multi-source synthesis, partial-knowledge handling, sub-question decomposition, honest boundaries
  - **Context formatting** with numbered `[片段N]` markers and source attribution
  - **Multi-hop detection** — auto-detects queries with multiple `？` and reminds LLM to answer each sub-question
- `test/eval_generation.py` — wired to use `RAGGenerator` instead of inline prompt

**Key prompt changes**:
```
v1.0: "请根据以下知识库内容回答用户问题"
v1.1: "主动综合多个片段 → 部分知识先回答已知 → 逐一处理子问题 → 只在确实没有时才说无法回答"
```

#### Actual Results (20 queries in v1.1 vs 5 in v1.0)

| Metric | v1.0 | v1.1 | Delta |
|--------|------|------|-------|
| **Relevancy** | 2.60/5 | **4.25/5** | **+1.65** |
| **Faithfulness** | 4.40/5 | 3.85/5 | -0.55 |
| MRR | 0.617 | 0.590 | -0.027 |
| Hit@2 | 0.60 | **0.70** | **+0.10** |
| Hit@5 | 0.75 | 0.75 | 0 |

Key findings:
- **Relevancy huge gain**: LLM now synthesizes instead of refusing. Zero queries scored 1-2 (v1.0: 60% scored 1).
- **Faithfulness tradeoff**: Richer synthesis from multiple chunks increases cross-chunk inaccuracy risk (known RAG tradeoff).
- **Hit@2 improvement**: BM25 sparse retrieval now properly contributes to early-position ranking via jieba.
- Results archived at: `test/results/v1.1_jieba_ragprompt/`

---

#### 3. LLM-as-Judge Relevancy Scoring Fix (3.2)

**Problem**: The Relevancy judge prompt treated "无法回答" as score 1 regardless of whether it was honest (knowledge truly missing) or a retrieval failure. In medical contexts, honest "I don't know" is safer than hallucination.

**Fix**: `test/eval_generation.py` `RELEVANCY_PROMPT` updated:
- Added distinction between "诚实无法回答" (honest, knowledge missing → 3-4/5) and "检索失败无法回答" (retrieval failure, knowledge present → 1-2/5)
- Explicit instruction: "诚实安全 > 编造信息"

---

### Files Changed

| File | Change |
|------|--------|
| `src/ingestion/embedding/sparse_encoder.py` | jieba tokenization |
| `src/core/query_engine/query_processor.py` | jieba keyword extraction |
| `src/core/response/rag_generator.py` | **New** — upgraded RAG prompt module |
| `test/eval_generation.py` | Wire RAGGenerator + fix Relevancy prompt |
| `requirements.txt` | Added jieba |
| `pyproject.toml` | Added jieba |

### Migration Notes

- Rebuild BM25 index after upgrade: `python scripts/ingest.py --path dataset/ --force`
- jieba falls back to regex tokenizer if not installed (graceful degradation)

---

## [v1.0] — 2026-05-12

### Initial Release

Full RAG pipeline implementation per DEV_SPEC phases A through I:

- **Phase A**: Project skeleton, config loading, directory tree
- **Phase B**: Pluggable architecture — LLM/Embedding/Splitter/VectorStore/Reranker/Evaluator factories with default backends (OpenAI, Azure, DeepSeek, Ollama, ChromaDB, RecursiveSplitter, CrossEncoder)
- **Phase C**: Ingestion pipeline — PDF/DOCX/XLSX/MD loaders, RecursiveCharacterTextSplitter, ChunkRefiner, MetadataEnricher, ImageCaptioner, DenseEncoder, SparseEncoder, BM25Indexer, VectorUpserter, ImageStorage, Pipeline orchestration
- **Phase D**: Retrieval — QueryProcessor, DenseRetriever, SparseRetriever, RRF Fusion, HybridSearch, RerankerOrchestrator
- **Phase F**: Trace infrastructure — TraceContext, JSON Lines logging, query/ingestion instrumentation
- **Phase G**: Streamlit Dashboard — 6 pages (Overview, Data Browser, Ingestion Manager, Ingestion Traces, Query Traces, Evaluation Panel)
- **Phase I**: README documentation

### v1.0 Evaluation Results

| Metric | v1.0 Score |
|--------|-----------|
| **Config** | DeepSeek-v4-flash + BGE-small-zh-v1.5 |
| **Knowledge Base** | 493 chunks from 8 documents (6 categories) |
| **MRR** | 0.617 |
| **Hit@3** | 0.700 |
| **Hit@5** | 0.750 |
| **NDCG@3** | 0.406 |
| **Faithfulness** | 4.4 / 5 |
| **Relevancy** | 2.6 / 5 |

Results archived at: `test/results/v1_bge-zh_deepseek-flash/`
