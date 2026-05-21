"""Dashboard page: Data Browser — view indexed documents and chunks."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st
    from src.core.settings import load_settings
    from src.libs.loader.file_integrity import list_processed
    from src.libs.vector_store.base_vector_store import VectorStoreFactory

    settings = load_settings()

    st.subheader("已摄入文档")

    docs = list_processed()
    if not docs:
        st.info("暂无已摄入文档。请先运行 ingest.py 或使用 Ingestion 管理页面上传文件。")
        return

    for doc in docs:
        with st.expander(f"📄 {Path(doc['file_path']).name} ({doc.get('chunk_count', '?')} chunks)"):
            st.write(f"**路径:** {doc['file_path']}")
            st.write(f"**Hash:** {doc['file_hash']}")
            st.write(f"**大小:** {doc.get('file_size', '?')} bytes")
            st.write(f"**摄入时间:** {doc.get('processed_at', '?')}")
