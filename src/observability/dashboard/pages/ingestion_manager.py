"""Dashboard page: Ingestion Manager — upload files and trigger ingestion."""

import os
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st
    from src.core.settings import load_settings
    from src.ingestion.pipeline import IngestionPipeline
    from src.libs.loader.file_integrity import list_processed

    settings = load_settings()
    pipeline = IngestionPipeline(settings)

    st.subheader("上传文件并触发摄取")

    uploaded_files = st.file_uploader(
        "选择文件 (PDF, DOCX, XLSX, MD)",
        type=["pdf", "docx", "xlsx", "md", "txt"],
        accept_multiple_files=True,
    )

    collection = st.text_input("Collection", value=settings.vector_store.collection_name)
    force = st.checkbox("强制重新摄入 (忽略SHA256检查)", value=False)

    if uploaded_files and st.button("🚀 开始摄取"):
        progress_bar = st.progress(0, "准备中...")
        status = st.status("摄取进度", expanded=True)

        tmp_dir = os.path.join("data", "uploads")
        os.makedirs(tmp_dir, exist_ok=True)

        total = len(uploaded_files)
        for i, uploaded in enumerate(uploaded_files):
            # Save to temp file
            tmp_path = os.path.join(tmp_dir, uploaded.name)
            with open(tmp_path, "wb") as fh:
                fh.write(uploaded.getbuffer())

            status.write(f"[{i+1}/{total}] Ingesting: {uploaded.name}")

            def on_progress(stage, cur, tot):
                status.write(f"  [{stage}] {cur}/{tot}")

            result = pipeline.run(tmp_path, collection=collection, force=force, on_progress=on_progress)

            if result.get("status") == "success":
                status.write(f"  ✅ {result.get('chunks', 0)} chunks")
            elif result.get("status") == "skipped":
                status.write(f"  ⏭️ Skipped (unchanged)")
            else:
                status.write(f"  ❌ {result.get('error', 'Unknown error')}")

            progress_bar.progress((i + 1) / total)

        status.write("✅ 全部完成!")
        st.rerun()

    st.divider()

    st.subheader("已摄入文档")
    docs = list_processed()
    if docs:
        for doc in docs:
            st.text(f"📄 {Path(doc['file_path']).name} — {doc.get('chunk_count', '?')} chunks")
    else:
        st.info("暂无已摄入文档")
