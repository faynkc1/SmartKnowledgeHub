"""Dashboard page: 智能导诊对话 — interactive multi-turn chat (v1.5)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))


def render():
    import streamlit as st

    st.markdown("### 智能导诊对话")
    st.caption("多轮对话测试 — 支持上下文追问与自动查询改写")

    # -- Lazy init ConversationalRAG --------------------------------------
    if "conversation_rag" not in st.session_state:
        from src.core.settings import load_settings
        settings = load_settings()
        from src.core.conversation import ConversationalRAG
        st.session_state.conversation_rag = ConversationalRAG(settings)

    if "chat_session_id" not in st.session_state:
        from src.core.conversation import generate_session_id
        st.session_state.chat_session_id = generate_session_id()

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    rag = st.session_state.conversation_rag
    sid = st.session_state.chat_session_id
    messages = st.session_state.chat_messages

    # -- Sidebar ----------------------------------------------------------
    with st.sidebar:
        st.subheader("会话信息")
        st.caption(f"会话ID: `{sid}`")

        from src.core.conversation import generate_session_id

        if st.button("新对话", use_container_width=True):
            st.session_state.chat_session_id = generate_session_id()
            st.session_state.chat_messages = []
            st.rerun()

        if st.button("结束对话", use_container_width=True):
            rag.end_session(sid)
            st.session_state.chat_session_id = generate_session_id()
            st.session_state.chat_messages = []
            st.rerun()

        st.divider()
        st.caption(f"消息数: {len(messages)}")

    # -- Display message history ------------------------------------------
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("is_clarification"):
                st.caption("(需要更多信息)")
            if msg.get("sources"):
                with st.expander("检索来源"):
                    for i, src in enumerate(msg["sources"]):
                        st.caption(f"[{i+1}] {src}")
            if msg.get("rewritten_query") and msg["rewritten_query"] != msg.get("original_query"):
                st.caption(f"改写查询: _{msg['rewritten_query']}_")

    # -- Chat input -------------------------------------------------------
    if prompt := st.chat_input("请输入您的问题..."):
        # Append user message
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                result = rag.chat(sid, prompt)

            st.write(result["answer"])

            if result["is_clarification"]:
                st.caption("(需要更多信息)")

            if result["sources"]:
                with st.expander("检索来源"):
                    for i, src in enumerate(result["sources"]):
                        st.caption(f"[{i+1}] {src}")

            if result["rewritten_query"] != prompt:
                st.caption(f"改写查询: _{result['rewritten_query']}_")

        # Store assistant message
        messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "is_clarification": result["is_clarification"],
            "rewritten_query": result["rewritten_query"],
            "original_query": prompt,
        })

        st.rerun()
