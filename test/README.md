# 智能导诊系统 — 自动化测试文档

## 测试概述

本测试套件对 RAG 智能导诊系统进行自动化评估，包含两个阶段：
1. **检索评估 (Retrieval Evaluation)** — 评估检索管道的检索质量
2. **生成评估 (Generation Evaluation)** — 评估 LLM 生成答案的质量

## 前置条件

### 1. 环境配置

```bash
# 将 .env.template 复制为 .env，填入你的 API Key
cp .env.template .env
# 编辑 .env 填入: OPENAI_API_KEY=sk-你的key
```

支持的 LLM 后端：
| Provider | 配置 |
|----------|------|
| OpenAI | `.env` 中填 `OPENAI_API_KEY` |
| Azure | `.env` 中填 `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT` |
| Ollama | `.env` 中填 `OLLAMA_BASE_URL` (默认 localhost:11434) |

修改 `config/settings.yaml` 中的 `llm.provider` 选择对应的后端。

### 2. 摄入知识库

```bash
python scripts/ingest.py --path dataset/
```

### 3. 安装依赖

```bash
pip install -e .
```

## 测试数据集

### golden_qa.json — 20 条多跳问答

位于 `test/test_data/golden_qa.json`，基于 `dataset/` 下的 6 份医院知识库文件构建：

| 文件 | 构建的问题覆盖 |
|------|------------|
| 护理工作手册 | CT/MRI 检查流程、对比剂安全、抢救药物、二甲双胍停药 |
| 学科简介 | 专家擅长领域、科室技术能力 |
| MRI 风险告知书 | 金属植入物风险、禁忌症热/机械/电子效应 |
| 护理问答集 (XLSX) | 检查前准备、报告时间、费用、预约、备孕 |
| 医保政策文件 | CT/MRI/X线/DR 定价、医保属性、胶片费用 |
| 设备分布 | 设备位置、型号、楼栋导航 |

**hops 分布**：
- 2-hop: 8 条
- 3-hop: 6 条
- 4-hop: 4 条
- 5-hop: 2 条

### queries.json — 15 条检索专用查询

位于 `test/test_data/queries.json`，用于纯检索评估（无需 LLM）。

## 评估指标

### 检索评估指标 (k = 2, 3, 4, 5)

| 指标 | 公式 | 说明 |
|------|------|------|
| Recall@k | |retrieved_k ∩ relevant| / |relevant| | 前k个结果中命中相关文档的比例 |
| Precision@k | |retrieved_k ∩ relevant| / k | 前k个结果中相关文档占比 |
| MRR | 1/rank_of_first_relevant | 第一个相关文档排名的倒数均值 |
| NDCG@k | DCG@k / IDCG@k | 归一化折损累计增益 |
| Hit@k | 1 if any relevant in top-k else 0 | 前k个结果中是否有命中 |

### 生成评估指标

| 指标 | 评分范围 | 说明 |
|------|---------|------|
| Faithfulness (忠实度) | 1-5 | 回答是否严格基于检索到的上下文 |
| Answer Relevancy (回答相关性) | 1-5 | 回答是否完整准确地覆盖了用户问题 |

评估方式：**LLM-as-Judge**，使用配置的 LLM 对每个 QA 对进行评分。

## 运行测试

```bash
# 完整评估（检索 + 生成）
python test/run_eval.py

# 仅检索评估
python test/run_eval.py --skip-generation

# 仅生成评估（前 5 条，控制费用）
python test/run_eval.py --skip-retrieval --limit 5

# 限制 QA 数量（快速验证）
python test/run_eval.py --limit 5
```

## 结果文件

测试完成后，结果保存在 `test/results/`：

```
test/results/
├── retrieval_results.json    # 检索评估详情
├── generation_results.json   # 生成评估详情
└── summary_report.json       # 汇总报告
```

每个结果文件包含：
- `summary` — 汇总指标均值
- `per_query` — 每条查询的详细指标

## 预期结果参考

基于 6 份知识库文档（约 170 条 FAQ + 护理手册全文 + 医保政策全文）：

| 指标 | 预期范围 | 备注 |
|------|---------|------|
| Recall@3 | 0.30-0.60 | 取决于 chunk 粒度与 hints 覆盖 |
| Precision@3 | 0.20-0.50 | 受 hints 召回方式影响 |
| MRR | 0.25-0.55 | 首位命中率 |
| Hit@5 | 0.50-0.80 | 前5结果至少命中1个 |
| Faithfulness | 3.5-4.5/5 | LLM 忠实度通常较高 |
| Answer Relevancy | 3.0-4.5/5 | 取决于检索召回质量 |

## 故障排查

| 问题 | 解决 |
|------|------|
| 知识库为空 | 先运行 `python scripts/ingest.py --path dataset/` |
| LLM API 错误 | 检查 `.env` 中 `OPENAI_API_KEY` 是否正确 |
| embedding 模型未安装 | `pip install sentence-transformers` |
| ChromaDB 连接失败 | 检查 `data/chroma/` 目录权限 |
