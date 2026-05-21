"""Dashboard page: Evaluation Panel — placeholder for Phase H."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st

    st.info("📊 评估面板")
    st.markdown("""
    此页面用于运行 RAG 评估任务并查看指标。

    **计划功能:**
    - 运行检索质量评估 (Hit Rate, MRR)
    - 运行生成质量评估 (Faithfulness, Answer Relevancy)
    - 历史评估结果对比

    *评估模块将在后续版本中实现。*
    """)

    st.divider()
    st.subheader("快速评估")

    from src.core.settings import load_settings
    from src.libs.evaluator.base_evaluator import CustomEvaluator, EvalInput

    settings = load_settings()

    col1, col2 = st.columns(2)
    with col1:
        test_query = st.text_input("测试查询", value="做CT增强前需要注意什么")
    with col2:
        golden_ids = st.text_input("期望的文档ID (逗号分隔)", value="")

    if st.button("运行快速评估"):
        evaluator = CustomEvaluator()

        from src.core.query_engine.hybrid_search import HybridSearch
        hybrid = HybridSearch(settings)
        results = hybrid.search(test_query, top_k=10)

        retrieved_ids = [r.chunk_id for r in results]
        golden = [x.strip() for x in golden_ids.split(",") if x.strip()]

        metrics = evaluator.evaluate([EvalInput(
            query=test_query,
            retrieved_ids=retrieved_ids,
            golden_ids=golden,
        )])

        st.subheader("评估结果")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Hit Rate", f"{metrics.hit_rate:.2%}")
        col2.metric("MRR", f"{metrics.mrr:.4f}")
        col3.metric("Precision", f"{metrics.precision:.2%}")
        col4.metric("Recall", f"{metrics.recall:.2%}")

        st.subheader("检索结果")
        for i, r in enumerate(results):
            st.write(f"  [{i+1}] {r.chunk_id[:20]}... — score={r.score:.4f}")
