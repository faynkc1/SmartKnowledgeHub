"""Dashboard page: System Overview."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st
    from src.core.settings import load_settings

    settings = load_settings()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("LLM Provider", settings.llm.provider)
        st.caption(f"Model: {settings.llm.model}")

    with col2:
        st.metric("Embedding", settings.embedding.provider)
        st.caption(f"Model: {settings.embedding.model}")

    with col3:
        st.metric("Vector Store", settings.vector_store.provider)
        st.caption(f"Collection: {settings.vector_store.collection_name}")

    st.divider()

    st.subheader("组件配置")

    config_tabs = st.tabs(["LLM", "Embedding", "Splitter", "Retrieval", "Reranker"])

    with config_tabs[0]:
        st.json({
            "provider": settings.llm.provider,
            "model": settings.llm.model,
            "temperature": settings.llm.temperature,
            "max_tokens": settings.llm.max_tokens,
        })

    with config_tabs[1]:
        st.json({
            "provider": settings.embedding.provider,
            "model": settings.embedding.model,
        })

    with config_tabs[2]:
        st.json({
            "provider": settings.splitter.provider,
            "chunk_size": settings.splitter.chunk_size,
            "chunk_overlap": settings.splitter.chunk_overlap,
        })

    with config_tabs[3]:
        st.json({
            "dense_top_k": settings.retrieval.dense_top_k,
            "sparse_top_k": settings.retrieval.sparse_top_k,
            "final_top_k": settings.retrieval.final_top_k,
            "rrf_k": settings.retrieval.rrf_k,
            "enable_rerank": settings.retrieval.enable_rerank,
        })

    with config_tabs[4]:
        st.json({
            "provider": settings.reranker.provider,
            "model": settings.reranker.model or "N/A",
        })

    st.divider()

    st.subheader("数据资产统计")
    try:
        from src.libs.vector_store.base_vector_store import VectorStoreFactory
        store = VectorStoreFactory.create(settings)
        stats = store.get_collection_stats()
        st.metric("已索引文档块", stats.get("count", "N/A"))
        st.json(stats)
    except Exception as e:
        st.warning(f"无法连接向量库: {e}")
