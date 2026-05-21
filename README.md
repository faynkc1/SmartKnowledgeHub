# Smart Knowledge Hub — 智能导诊系统

基于 RAG 的医院放射科智能导诊问答系统，支持多轮对话、混合检索与自动查询改写。

**当前版本：v1.5** — 多轮对话 + 按行切分 + Cross-Encoder 精排 + 查询扩展

## 快速开始

### 1. 环境准备

```bash
conda create -n chongqingyike python=3.12
conda activate chongqingyike
pip install -r requirements.txt
```

### 2. 配置

编辑 `config/settings.yaml`，关键配置项：

```yaml
llm:
  provider: deepseek
  model: deepseek-v4-flash
  api_key: ${DEEPSEEK_API_KEY}

embedding:
  provider: sentence-transformers
  model: BAAI/bge-small-zh-v1.5

reranker:
  provider: cross_encoder
  model: BAAI/bge-reranker-base

conversation:
  session_timeout_minutes: 2
  max_history_turns: 10
  enable_query_rewriting: true
```

在项目根目录创建 `.env` 文件：
```
DEEPSEEK_API_KEY=sk-xxxxxxxx
```

### 3. 摄入文档

```bash
python scripts/ingest.py --path dataset/
python scripts/ingest.py --path dataset/ --force   # 强制重建
```

### 4. 查询

```bash
# 单次查询（仅检索）
python scripts/query.py --query "MRI平扫多少钱？"

# 多轮对话
python scripts/query.py --interactive
```

### 5. 启动 Dashboard

```bash
streamlit run src/observability/dashboard/app.py
```

浏览器打开 http://localhost:8501，导航到「智能导诊对话」体验多轮交互。

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    ConversationalRAG                     │
│              (多轮对话编排器 — v1.5)                       │
│                                                         │
│  session_id + query                                     │
│       │                                                 │
│       ├──► ConversationManager ──► Session 管理          │
│       │       (内存存储, TTL 过期, 后台清理)                │
│       │                                                 │
│       ├──► QueryRewriter ──► LLM 判断 + 改写 / 反问      │
│       │       (一次 LLM 调用完成全部决策)                   │
│       │                                                 │
│       └──► RAGGenerator ──► 检索 → 精排 → 生成           │
│               (注入对话历史 messages)                     │
└─────────────────────────────────────────────────────────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
     HybridSearch     Reranker        LLM
     (Dense+Sparse    (Cross-Encoder)  (DeepSeek)
      + RRF Fusion)
```

### 检索链路

```
用户查询（可能是改写后的）
  │
  ├─► QueryProcessor ──► jieba 分词 + 医疗同义词扩展
  │
  ├─► DenseRetriever  ──► BGE-small-zh-v1.5 → ChromaDB (top_k=20)
  ├─► SparseRetriever ──► jieba + BM25 (top_k=20)
  │
  ├─► RRF Fusion ──► 合并排名 (k=60)
  │
  ├─► Cross-Encoder Reranker ──► BGE-Reranker-base (20→5)
  │
  └─► RAGGenerator ──► DeepSeek-v4-flash 生成答案
```

### 摄入链路

```
文件 (PDF/DOCX/XLSX/MD)
  │
  ├─► Loader ──► Document {text, metadata}
  │
  ├─► DocumentChunker ──► 分流：
  │     ├─ prose 文档 (chunk_size=300, overlap=150)
  │     └─ table 文档 (按行切分, 保持行原子性)
  │
  ├─► ChunkRefiner ──► 规则去噪
  ├─► MetadataEnricher ──► 标题/摘要/标签
  │
  ├─► DenseEncoder ──► BGE-small-zh-v1.5 → ChromaDB
  ├─► SparseEncoder ──► jieba → BM25 倒排索引
  │
  └─► FileIntegrity ──► SHA256 增量检测 (SQLite)
```

## 项目结构

```
chongqingyike_1/
├── config/
│   ├── settings.yaml                  # 主配置 (LLM/Embedding/Reranker/Conversation)
│   └── prompts/
│       ├── query_rewriting.txt        # 多轮查询改写 (v1.5)
│       ├── rerank.txt                 # LLM Reranker 评分
│       ├── chunk_refinement.txt       # Chunk 去噪精炼
│       └── image_captioning.txt       # 图片描述
│
├── src/
│   ├── core/
│   │   ├── settings.py                # 配置加载 + 所有 Settings dataclass
│   │   ├── types.py                   # Document / Chunk / RetrievalResult
│   │   ├── trace/
│   │   │   └── trace_context.py       # 链路追踪上下文
│   │   ├── query_engine/              # 检索管线
│   │   │   ├── query_processor.py     # jieba 分词 + 同义词扩展 (v1.3)
│   │   │   ├── dense_retriever.py     # 语义检索 (ChromaDB)
│   │   │   ├── sparse_retriever.py    # BM25 关键词检索
│   │   │   ├── hybrid_search.py       # Dense + Sparse + RRF 编排
│   │   │   ├── fusion.py              # RRF 融合算法
│   │   │   └── reranker.py            # RerankerOrchestrator
│   │   ├── response/
│   │   │   └── rag_generator.py       # RAG 答案生成 (v1.5: 支持对话历史)
│   │   └── conversation/              # 多轮对话 (v1.5)
│   │       ├── __init__.py
│   │       ├── session_manager.py     # Session / ConversationManager
│   │       ├── query_rewriter.py      # LLM 查询改写
│   │       └── orchestrator.py        # ConversationalRAG 入口
│   │
│   ├── libs/                          # 可插拔抽象层
│   │   ├── llm/                       # LLM: OpenAI / Azure / DeepSeek / Ollama
│   │   ├── embedding/                 # Embedding: ST / OpenAI / Azure / Ollama
│   │   ├── splitter/                  # 文本切分
│   │   ├── vector_store/              # ChromaDB
│   │   ├── reranker/                  # Reranker: None / LLM / Cross-Encoder
│   │   ├── evaluator/                 # CustomEvaluator
│   │   └── loader/                    # 文档加载: PDF / DOCX / XLSX / MD
│   │
│   ├── ingestion/                     # 摄入管线
│   │   ├── pipeline.py                # 主编排
│   │   ├── document_manager.py        # 跨存储文档生命周期
│   │   ├── chunking/
│   │   │   └── document_chunker.py    # 分流: 按行切分 / 递归切分 (v1.4)
│   │   ├── transform/                 # ChunkRefiner / MetadataEnricher / ImageCaptioner
│   │   ├── embedding/                 # DenseEncoder / SparseEncoder / BatchProcessor
│   │   └── storage/                   # BM25Indexer / VectorUpserter / ImageStorage
│   │
│   └── observability/                 # 可观测性
│       ├── logger.py                  # JSON Lines 日志
│       └── dashboard/                 # Streamlit 管理面板
│           ├── app.py                 # 路由 + 导航
│           └── pages/
│               ├── overview.py        # 系统总览
│               ├── data_browser.py    # 数据浏览器
│               ├── chat.py            # 智能导诊对话 (v1.5)
│               ├── ingestion_manager.py
│               ├── ingestion_traces.py
│               ├── query_traces.py
│               └── evaluation_panel.py
│
├── scripts/
│   ├── ingest.py                      # 文档摄入
│   ├── query.py                       # CLI 查询 (--interactive 多轮)
│   └── start_dashboard.py             # Dashboard 启动
│
├── test/                              # 评估基础设施
│   ├── test_data/golden_qa.json       # 20 个多跳 QA
│   ├── eval_retrieval.py              # 检索指标评估
│   ├── eval_generation.py             # 生成质量评估 (LLM-as-Judge)
│   ├── compare_versions.py            # 版本对比
│   └── results/                       # 各版本评估结果归档
│
├── data/chroma/                       # ChromaDB 持久化
├── logs/                              # JSON Lines 追踪日志
├── dataset/                           # 原始知识库文档
├── CHANGELOG.md                       # 版本演进记录
└── README.md
```

## 核心模块说明

### 文档切分 (v1.4)

`DocumentChunker` 按 `doc_category` 分流处理：

| doc_category | 切分策略 | 说明 |
|-------------|---------|------|
| `pricing`, `equipment`, `faq` | 按行切分 | Markdown 表行 / 纯文本编号行，每行独立成 chunk |
| 其他 (nursing_manual, culture, expert_intro 等) | 递归切分 | chunk_size=300, overlap=150 |

### 查询处理 (v1.3)

`QueryProcessor`:
- jieba 中文分词 + 去停用词
- 医疗同义词扩展 (CT↔计算机体层, 价格↔费用↔多少钱 等 11 组)
- 生成 ≤3 个查询变体，多路检索后合并去重

### 多轮对话 (v1.5)

`ConversationalRAG` 编排三个组件：

| 组件 | 作用 |
|------|------|
| `ConversationManager` | 内存会话存储，2 分钟空闲过期，后台线程清理 |
| `QueryRewriter` | LLM 判断 query 歧义程度 → `use_as_is` / `rewrite` / `clarify` |
| `RAGGenerator` | 检索 + 精排 + 生成，注入对话历史 messages |

会话过期后用户的新消息即使包含指代词也会触发反问而非改写（因为历史已丢失）。

### 文档分类

`IngestionPipeline._classify_document()` 根据文件名自动标注类别：

| 关键词 | doc_category |
|--------|-------------|
| 护理 + 手册/工作 | nursing_manual |
| 设备/分布 | equipment |
| 文化墙/文化 | culture |
| 风险告知/植入物/磁共振检查 | risk_consent |
| 学科简介/学科 | expert_intro |
| 日常素材/综合组/问答 | faq |
| 医保 | pricing |

## 配置说明

`config/settings.yaml` 关键字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `llm.provider` | str | deepseek / openai / azure / ollama |
| `llm.model` | str | deepseek-v4-flash / gpt-4o 等 |
| `llm.temperature` | float | 生成温度 (默认 0.1) |
| `embedding.provider` | str | sentence-transformers (本地, 免 API) |
| `embedding.model` | str | BAAI/bge-small-zh-v1.5 |
| `vector_store.provider` | str | chroma |
| `splitter.chunk_size` | int | 300 (prose 文档用) |
| `splitter.chunk_overlap` | int | 150 |
| `retrieval.dense_top_k` | int | 粗排召回数 (20) |
| `retrieval.sparse_top_k` | int | BM25 召回数 (20) |
| `retrieval.final_top_k` | int | 融合后结果数 (20) |
| `retrieval.rrf_k` | int | RRF 参数 (60) |
| `retrieval.enable_rerank` | bool | 是否启用精排 (true) |
| `reranker.provider` | str | cross_encoder / llm / none |
| `reranker.model` | str | BAAI/bge-reranker-base |
| `reranker.final_k` | int | 精排后返回数 (5) |
| `conversation.session_timeout_minutes` | int | 会话过期时间 (2) |
| `conversation.max_history_turns` | int | 最大历史轮数 (10) |
| `conversation.enable_query_rewriting` | bool | 是否启用查询改写 (true) |

## Dashboard 页面

| 页面 | 功能 |
|------|------|
| 系统总览 | LLM / Embedding / VectorStore 配置 + 数据统计 |
| 数据浏览器 | 已摄入文档列表 |
| **智能导诊对话** | 多轮对话测试 (v1.5)，支持改写展示 + 来源追溯 |
| Ingestion 管理 | 文件上传 + 摄入进度 |
| Ingestion 追踪 | 摄入历史 + 各阶段耗时 |
| Query 追踪 | 查询历史 + Dense/Sparse 对比 |
| 评估面板 | 快速检索评估 |

## 版本演进

| 版本 | 日期 | 核心改动 |
|------|------|---------|
| v1.0 | 2026-05-12 | 初始 RAG 管线 (chunk_size=800, RRF, Faith=4.40, Rel=2.60) |
| v1.1 | 2026-05-12 | jieba 分词 + RAG Prompt 升级 (Rel 2.60→4.25) |
| v1.2 | 2026-05-12 | LLM Reranker + Chunk Citation |
| v1.3 | 2026-05-12 | Cross-Encoder + chunk_size=300 + 查询扩展 + doc_category |
| v1.4 | 2026-05-12 | 表格数据按行切分 (pricing/equipment/faq) |
| v1.5 | 2026-05-12 | 多轮对话: 查询改写 + 会话管理 + 反问引导 |

详见 [CHANGELOG.md](CHANGELOG.md)
