# Smart Knowledge Hub — 智能导诊系统

基于 RAG 的医院放射科智能导诊问答系统，支持多轮对话、混合检索、意图路由与结构化 Text-to-SQL 查询。

**当前版本：v1.7** — QueryPlanner 任务规划 + Schema RAG + Text-to-SQL + 多轮对话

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

# MySQL (结构化 Text-to-SQL 路径，可选)
mysql:
  host: ${MYSQL_HOST}
  port: 3306
  user: ${MYSQL_USER}
  password: ${MYSQL_PASSWORD}
  database: hospital_radiology
```

在项目根目录创建 `.env` 文件：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
# 可选 — 启用 Text-to-SQL 路径:
# MYSQL_HOST=localhost
# MYSQL_USER=root
# MYSQL_PASSWORD=yourpassword
```

### 3. 构建 Schema 知识库

```bash
python scripts/build_schema_kb.py --path dataset/
```

### 4. 摄入文档

```bash
python scripts/ingest.py --path dataset/
python scripts/ingest.py --path dataset/ --force   # 强制重建
```

### 5. 查询

```bash
# 单次查询
python scripts/query.py --query "MRI平扫多少钱？"

# 多轮对话
python scripts/query.py --interactive
```

### 6. 启动 Dashboard

```bash
streamlit run src/observability/dashboard/app.py
```

浏览器打开 http://localhost:8501。

## 系统架构

```
                          ┌─────────────────────┐
                          │   ConversationalRAG  │
                          │   (多轮对话编排器)     │
                          └──────────┬──────────┘
                                     │
                  ┌──────────────────┼──────────────────┐
                  ▼                  ▼                  ▼
           SessionManager      QueryRewriter       RAGGenerator
           (会话+历史)          (LLM 改写/反问)       (检索+生成)
                                                         │
                                     ┌───────────────────┴───────────────────┐
                                     ▼                                       ▼
                              QueryPlanner                          StructuredQueryEngine
                           (LLM 任务分解)                            (Text-to-SQL 路径)
                                     │                                       │
                     ┌───────────────┴───────────────┐              ┌────────┼────────┐
                     ▼                               ▼              ▼        ▼        ▼
              structured tasks              unstructured tasks  Schema    SQL      SQL
                     │                               │         Retriever Generator Executor
                     ▼                               ▼
          StructuredQueryEngine              HybridSearch
                     │                    (Dense+Sparse+RRF)
                     │                               │
                     │                               ▼
                     │                      RerankerOrchestrator
                     │                       (Cross-Encoder)
                     │                               │
                     └───────────────┬───────────────┘
                                     ▼
                              ResultFusion
                          (结构化+非结构化融合)
                                     │
                                     ▼
                               LLM 生成答案
```

### 查询链路 (v1.7)

```
用户 query
  │
  ├─ Step 1: SessionManager — 获取/创建会话，加载历史对话
  │
  ├─ Step 2: QueryRewriter — LLM 判断歧义程度
  │     ├─ use_as_is → 原样使用
  │     ├─ rewrite   → 指代消解/省略补全
  │     └─ clarify   → 生成反问（跳过检索）
  │
  ├─ Step 3: QueryPlanner — LLM 分解为子任务
  │     "2号楼有哪些CT设备?做增强CT前要注意什么?"
  │     → [t1:structured(设备列表), t2:unstructured(注意事项)]
  │
  ├─ Step 4: 按 task type 分派
  │     ├─ structured → SchemaRetriever → SQLGenerator → SQLExecutor (retry×3)
  │     └─ unstructured → QueryProcessor → DenseRetriever + SparseRetriever
  │                        → RRF Fusion → Cross-Encoder Reranker
  │
  ├─ Step 5: ResultFusion — 结构化结果优先 + 文档片段补充
  │
  └─ Step 6: LLM 综合生成最终答案
```

### 摄入链路

```
文件 (PDF/DOCX/XLSX/MD)
  │
  ├─ SHA256 完整性检查 (SQLite) — 跳过未变化文件
  ├─ Document Loading — PDF/DOCX/XLSX/MD 自动路由
  ├─ 文档分类 — 文件名规则 → doc_category (7 类)
  ├─ Document Chunking — 分流策略
  │     ├─ pricing/equipment/faq: 行级原子切分
  │     └─ 其他: 递归切分 (chunk_size=300, overlap=150)
  ├─ Transform — ChunkRefiner + MetadataEnricher
  ├─ Dual Encoding — Dense (BGE) + Sparse (BM25)
  └─ Triple Storage — ChromaDB + BM25 Index + Images
```

### Schema 知识库

```
结构化文件 (XLSX/DOCX 表格)
  │
  ├─ SchemaExtractor — 提取表名、列名、类型、示例值
  ├─ SchemaKBBuilder
  │     ├─ 表级 chunk — DDL 全字段 + 业务描述
  │     └─ 字段级 chunk — 字段名 + 类型 + 描述 + 示例值
  └─ 存入 ChromaDB collection: schema_knowledge
     用于 Text-to-SQL 时的表/字段语义检索
```

## 项目结构

```
chongqingyike_1/
├── config/
│   ├── settings.yaml
│   └── prompts/
│       ├── query_rewriting.txt        # 多轮查询改写
│       ├── query_planning.txt         # 任务规划 (v1.7)
│       ├── sql_generation.txt         # Text-to-SQL 生成 (v1.6)
│       ├── sql_repair.txt             # SQL 修复重试 (v1.6)
│       ├── schema_description.txt     # 表/字段描述生成 (v1.6)
│       ├── intent_decomposition.txt   # (旧版) 意图分解
│       ├── rerank.txt
│       ├── chunk_refinement.txt
│       └── image_captioning.txt
│
├── src/
│   ├── core/
│   │   ├── settings.py               # 配置加载 + Settings dataclasses
│   │   ├── types.py                  # Document / Chunk / RetrievalResult / ImageRef
│   │   ├── trace/trace_context.py    # 链路追踪上下文
│   │   ├── conversation/             # 多轮对话
│   │   │   ├── orchestrator.py       # ConversationalRAG 入口
│   │   │   ├── session_manager.py    # Session / ConversationManager (TTL)
│   │   │   └── query_rewriter.py     # LLM 查询改写/反问
│   │   ├── query_engine/             # 检索管线
│   │   │   ├── query_planner.py      # LLM 任务分解 (v1.7)
│   │   │   ├── structured_query_engine.py  # Text-to-SQL 编排 (v1.6)
│   │   │   ├── schema_retriever.py   # Schema 语义检索 (v1.6)
│   │   │   ├── sql_generator.py      # LLM SQL 生成 (v1.6)
│   │   │   ├── sql_executor.py       # 安全 SQL 执行 + 重试 (v1.6)
│   │   │   ├── hybrid_search.py      # Dense+Sparse+RRF 编排
│   │   │   ├── query_processor.py    # jieba 分词 + 同义词扩展
│   │   │   ├── dense_retriever.py    # ChromaDB 语义检索
│   │   │   ├── sparse_retriever.py   # BM25 关键词检索
│   │   │   ├── fusion.py             # RRF 融合算法
│   │   │   ├── reranker.py           # RerankerOrchestrator
│   │   │   └── intent_router.py      # (旧版) 规则意图路由
│   │   └── response/
│   │       └── rag_generator.py      # RAG 生成 + ResultFusion
│   │
│   ├── libs/                         # 可插拔抽象层
│   │   ├── llm/                      # LLM: OpenAI/Azure/DeepSeek/Ollama
│   │   ├── embedding/                # Embedding: ST/OpenAI/Azure/Ollama
│   │   ├── splitter/                 # RecursiveCharacterTextSplitter
│   │   ├── vector_store/             # ChromaDB (支持多 collection)
│   │   ├── reranker/                 # None / LLM / Cross-Encoder
│   │   ├── loader/                   # PDF / DOCX / XLSX / MD
│   │   └── evaluator/                # CustomEvaluator
│   │
│   ├── ingestion/                    # 摄入管线
│   │   ├── pipeline.py               # 主编排 (完整性→加载→切分→变换→编码→存储)
│   │   ├── document_manager.py       # 跨存储文档生命周期管理
│   │   ├── chunking/document_chunker.py    # 分流切分 (行级/递归)
│   │   ├── transform/                # ChunkRefiner / MetadataEnricher / ImageCaptioner
│   │   ├── embedding/                # DenseEncoder / SparseEncoder / BatchProcessor
│   │   ├── storage/                  # BM25Indexer / VectorUpserter / ImageStorage
│   │   └── schema_kb/                # Schema 知识库 (v1.6)
│   │       ├── schema_extractor.py   # 表结构提取
│   │       └── schema_kb_builder.py  # 表级+字段级 Chunk 构建
│   │
│   └── observability/                # 可观测性
│       ├── logger.py                 # JSON Lines 日志
│       └── dashboard/                # Streamlit 管理面板 (7 页)
│           ├── app.py
│           └── pages/
│               ├── overview.py       # 系统总览
│               ├── data_browser.py   # 数据浏览器
│               ├── chat.py           # 智能导诊对话
│               ├── ingestion_manager.py
│               ├── ingestion_traces.py
│               ├── query_traces.py
│               └── evaluation_panel.py
│
├── scripts/
│   ├── ingest.py                     # 文档摄入 CLI
│   ├── build_schema_kb.py            # Schema 知识库构建 (v1.6)
│   ├── query.py                      # CLI 查询 (--interactive)
│   └── start_dashboard.py            # Dashboard 启动
│
├── test/
│   ├── test_data/golden_qa.json      # 20 个多跳 QA
│   ├── eval_retrieval.py             # Hit@k / MRR / NDCG
│   ├── eval_generation.py            # Faithfulness / Relevancy
│   ├── run_eval.py                   # 评估编排
│   └── results/                      # 各版本评估归档
│
├── data/                             # 运行态数据
│   ├── chroma/                       # ChromaDB (hospital_knowledge + schema_knowledge)
│   ├── db/                           # SQLite (SHA256 完整性追踪) + BM25 索引
│   └── images/                       # 提取的图片
│
├── dataset/                          # 原始知识库文档
├── CHANGELOG.md
└── README.md
```

## 核心模块说明

### 查询任务规划 (v1.7)

`QueryPlanner` 使用 LLM 将用户查询分解为类型化子任务：

| 任务类型 | 路径 | 示例 |
|---------|------|------|
| structured | SchemaRetriever → SQLGenerator → SQLExecutor | "2号楼CT设备列表"、"MRI平扫价格" |
| unstructured | QueryProcessor → HybridSearch → Reranker | "增强CT检查前注意事项"、"对比剂过敏处理" |

一次查询可同时产出多种类型任务，各自独立执行后融合结果。

### 结构化查询 (v1.6)

`StructuredQueryEngine` 实现完整的 Text-to-SQL 管线：

- **SchemaRetriever**: 语义检索 `schema_knowledge` collection，找到相关表和字段 DDL
- **SQLGenerator**: LLM 根据 schema 上下文 + 查询生成 SELECT 语句
- **SQLExecutor**: 安全执行 (仅允许 SELECT)，失败后自动修复重试 (最多 3 次)

MySQL 未配置时，结构化路径返回友好提示，LLM 根据非结构化检索结果回答。

### 文档切分 (v1.4)

`DocumentChunker` 按 `doc_category` 分流处理：

| doc_category | 切分策略 | 说明 |
|-------------|---------|------|
| pricing, equipment, faq | 按行切分 | Markdown 表行 / 纯文本编号行，每行独立成 chunk |
| 其他 | 递归切分 | chunk_size=300, overlap=150 |

### 多轮对话 (v1.5)

`ConversationalRAG` 编排三个组件：

| 组件 | 作用 |
|------|------|
| SessionManager | 内存会话存储，2 分钟空闲过期，后台线程清理 |
| QueryRewriter | LLM 判断 query 歧义 → use_as_is / rewrite / clarify |
| RAGGenerator | 任务规划 → 双路检索 → 融合生成 |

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

| 配置段 | 字段 | 类型 | 说明 |
|--------|------|------|------|
| llm | provider | str | deepseek / openai / azure / ollama |
| llm | model | str | deepseek-v4-flash / gpt-4o |
| llm | temperature | float | 生成温度 (0.1) |
| embedding | provider | str | sentence-transformers (本地) |
| embedding | model | str | BAAI/bge-small-zh-v1.5 |
| vector_store | provider | str | chroma |
| splitter | chunk_size | int | 300 (prose 文档) |
| splitter | chunk_overlap | int | 150 |
| retrieval | dense_top_k | int | 20 |
| retrieval | sparse_top_k | int | 20 |
| retrieval | rrf_k | int | 60 |
| reranker | provider | str | cross_encoder / llm / none |
| reranker | model | str | BAAI/bge-reranker-base |
| reranker | final_k | int | 5 |
| conversation | session_timeout_minutes | int | 2 |
| conversation | max_history_turns | int | 10 |
| conversation | enable_query_rewriting | bool | true |
| schema_kb | collection_name | str | schema_knowledge |
| schema_kb | top_k | int | 5 |
| mysql | host/port/user/password/database | - | 可选，启用 Text-to-SQL |
| mysql | max_retries | int | 3 |

## Dashboard 页面

| 页面 | 功能 |
|------|------|
| 系统总览 | LLM / Embedding / VectorStore 配置 + 数据统计 |
| 数据浏览器 | 已摄入文档列表 + 知识库内容浏览 |
| 智能导诊对话 | 多轮对话测试，支持改写展示 + 来源追溯 |
| Ingestion 管理 | 文件上传 + 摄入进度 |
| Ingestion 追踪 | 摄入历史 + 各阶段耗时 |
| Query 追踪 | 查询历史 + Dense/Sparse 对比 |
| 评估面板 | 快速检索评估 |

## 版本演进

| 版本 | 核心改动 |
|------|---------|
| v1.0 | 初始 RAG 管线 (chunk_size=800, RRF, 8 documents) |
| v1.1 | jieba 分词 + RAG Prompt 升级 (多片段综合/部分知识) |
| v1.2 | LLM Reranker + Chunk Citation + Judge 修复 |
| v1.3 | Cross-Encoder + chunk_size=300 + 查询扩展 + doc_category |
| v1.4 | 表格数据按行切分 (pricing/equipment/faq) |
| v1.5 | 多轮对话: SessionManager + QueryRewriter + 反问引导 |
| v1.6 | Schema KB + Text-to-SQL 管线 + IntentRouter |
| **v1.7** | **QueryPlanner (LLM 任务规划) 替换规则路由** |

详见 [CHANGELOG.md](CHANGELOG.md)
