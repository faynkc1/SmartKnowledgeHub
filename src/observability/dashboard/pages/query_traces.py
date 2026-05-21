"""Dashboard page: Query Traces — view query trace history."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st
    import pandas as pd
    from src.observability.logger import read_traces

    st.subheader("Query 追踪历史")

    # Search filter
    query_filter = st.text_input("按 Query 关键词搜索", "")

    traces = read_traces(trace_type="query", limit=100)

    if not traces:
        st.info("暂无 Query 追踪记录。请先运行 query.py 进行查询。")
        return

    # Filter
    if query_filter:
        traces = [t for t in traces if query_filter.lower() in str(t).lower()]

    # Summary table
    rows = []
    for t in traces:
        rows.append({
            "Trace ID": t.get("trace_id", ""),
            "Started": t.get("started_at", ""),
            "Total (ms)": t.get("total_elapsed_ms", 0),
            "Stages": len(t.get("stages", [])),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    # Detail view
    st.divider()
    st.subheader("详情")

    for t in traces:
        with st.expander(f"Trace {t.get('trace_id', '?')} — {t.get('total_elapsed_ms', 0):.0f}ms"):
            stages = t.get("stages", [])
            if stages:
                stage_data = {
                    s["name"]: max(s.get("elapsed_ms", 0), 1) for s in stages
                }
                st.bar_chart(stage_data)

                col1, col2 = st.columns(2)
                for i, s in enumerate(stages):
                    with col1 if i % 2 == 0 else col2:
                        st.metric(
                            f"Stage: {s['name']}",
                            f"{s.get('elapsed_ms', 0):.1f}ms",
                        )
                        if s.get("details"):
                            st.caption(str(s["details"])[:200])
