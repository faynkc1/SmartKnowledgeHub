"""Streamlit Dashboard for Smart Knowledge Hub.

Six-page visual management platform:
- Overview: System configuration and stats
- Data Browser: Browse indexed documents and chunks
- Ingestion Manager: Upload files and trigger ingestion
- Ingestion Traces: View ingestion trace history
- Query Traces: View query trace history
- Evaluation: Placeholder for evaluation panel

Usage:
    streamlit run src/observability/dashboard/app.py
    or: python scripts/start_dashboard.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))


def main():
    import streamlit as st

    st.set_page_config(
        page_title="Smart Knowledge Hub",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("🏥 智能导诊知识库")
    st.sidebar.caption("Radiology Knowledge Hub")

    # Navigation
    pages = {
        "系统总览": "overview",
        "数据浏览器": "data_browser",
        "智能导诊对话": "chat",
        "Ingestion 管理": "ingestion_manager",
        "Ingestion 追踪": "ingestion_traces",
        "Query 追踪": "query_traces",
        "评估面板": "evaluation_panel",
    }

    selected = st.sidebar.radio("导航", list(pages.keys()))

    page_module = pages[selected]
    st.title(selected)

    if page_module == "overview":
        from src.observability.dashboard.pages import overview
        overview.render()
    elif page_module == "data_browser":
        from src.observability.dashboard.pages import data_browser
        data_browser.render()
    elif page_module == "chat":
        from src.observability.dashboard.pages import chat
        chat.render()
    elif page_module == "ingestion_manager":
        from src.observability.dashboard.pages import ingestion_manager
        ingestion_manager.render()
    elif page_module == "ingestion_traces":
        from src.observability.dashboard.pages import ingestion_traces
        ingestion_traces.render()
    elif page_module == "query_traces":
        from src.observability.dashboard.pages import query_traces
        query_traces.render()
    elif page_module == "evaluation_panel":
        from src.observability.dashboard.pages import evaluation_panel
        evaluation_panel.render()


if __name__ == "__main__":
    main()
