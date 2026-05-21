"""Dashboard page: Ingestion Traces — view ingestion trace history."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st
    import pandas as pd
    from src.observability.logger import read_traces

    st.subheader("Ingestion 追踪历史")

    traces = read_traces(trace_type="ingestion", limit=50)

    if not traces:
        st.info("暂无 Ingestion 追踪记录。请先运行 ingest.py 摄入数据。")
        return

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
                # Horizontal bar chart of stage timing
                stage_data = {
                    s["name"]: max(s.get("elapsed_ms", 0), 1) for s in stages
                }
                st.bar_chart(stage_data)

                for s in stages:
                    st.write(f"**{s['name']}**: {s.get('elapsed_ms', 0):.1f}ms")
                    if s.get("details"):
                        st.json(s["details"])
