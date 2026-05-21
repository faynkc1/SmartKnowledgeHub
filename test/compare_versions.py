"""Quick script to compare v1.0 v1.1 v1.2 evaluation results."""
import json
from datetime import datetime

# Load all versions
with open('test/results/v1.2_reranker/generation_results.json', encoding='utf-8') as f:
    gen12 = json.load(f)
with open('test/results/v1.2_reranker/retrieval_results.json', encoding='utf-8') as f:
    ret12 = json.load(f)
with open('test/results/v1.1_jieba_ragprompt/summary_report.json', encoding='utf-8') as f:
    v11 = json.load(f)
with open('test/results/v1_bge-zh_deepseek-flash/summary_report.json', encoding='utf-8') as f:
    v10 = json.load(f)

sep = "=" * 65
print(sep)
print(f"{'Metric':<24} {'v1.0':>8} {'v1.1':>8} {'v1.2':>8} {'Delta':>9}")
print(sep)

# Retrieval
for label, key, fmt, v10key in [
    ("MRR", "average_mrr", ".4f", "retrieval"),
    ("Hit@2", "Hit@2", ".2f", "retrieval"),
    ("Hit@3", "Hit@3", ".2f", "retrieval"),
    ("Hit@5", "Hit@5", ".2f", "retrieval"),
    ("NDCG@3", "NDCG@3", ".4f", "retrieval"),
]:
    if v10key == "retrieval":
        a = v10["retrieval"]["metrics_per_k"][key] if key in v10["retrieval"]["metrics_per_k"] else v10["retrieval"][key]
        b = v11["retrieval"]["metrics_per_k"][key] if key in v11["retrieval"]["metrics_per_k"] else v11["retrieval"][key]
    else:
        a = v10[key] if v10key == "direct" else v10["retrieval"]["metrics_per_k"][key]
        b = v11[key] if v10key == "direct" else v11["retrieval"]["metrics_per_k"][key]
    # Handle nested vs flat keys
    if key == "average_mrr":
        a = v10["retrieval"]["average_mrr"]
        b = v11["retrieval"]["average_mrr"]
    elif key in ("Hit@2", "Hit@3", "Hit@5", "NDCG@3"):
        a = v10["retrieval"]["metrics_per_k"][key]
        b = v11["retrieval"]["metrics_per_k"][key]
    else:
        a, b = 0, 0
    c = ret12["summary"]["metrics_per_k"][key] if key != "average_mrr" else ret12["summary"]["average_mrr"]
    print(f"{label:<24} {a:>8{fmt}} {b:>8{fmt}} {c:>8{fmt}} {c-a:>+9{fmt}}")

print("-" * 65)

# Generation
for label, key in [("Faithfulness", "average_faithfulness"), ("Relevancy", "average_relevancy")]:
    a = v10["generation"][key]
    b = v11["generation"][key]
    c = gen12["summary"][key]
    print(f"{label:<24} {a:>8.2f} {b:>8.2f} {c:>8.2f} {c-a:>+9.2f}")

print(sep)
print()
print("Version changes:")
print("  v1.0: BGE-zh, DeepSeek-v4-flash, regex, simple prompt")
print("  v1.1: + jieba, + upgraded RAG prompt, + judge fix")
print("  v1.2: + LLM Reranker, + judge context aligned, + chunk citation")

# Save report
report = {
    "timestamp": datetime.now().isoformat(),
    "version": "v1.2",
    "changes": ["LLM Reranker enabled", "Judge context aligned with generation", "Chunk citation in prompt"],
    "retrieval": ret12["summary"],
    "generation": gen12["summary"],
}
with open("test/results/v1.2_reranker/summary_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print()
print("Report saved.")
