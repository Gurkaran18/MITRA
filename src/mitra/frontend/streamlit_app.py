"""MITRA Streamlit frontend.

    MITRA_API_URL=http://localhost:8000 streamlit run src/mitra/frontend/streamlit_app.py

A thin UI over the FastAPI backend: every safety, routing, retrieval and agent decision is
made by the API. This file only renders what the API returns.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from mitra.frontend.client import (
    KIND_BANNER,
    ApiError,
    MitraClient,
    describe_agents,
    format_reply,
    friendly_error,
)

DISCLAIMER = (
    "MITRA is an educational wellness-support prototype. It is **not** a diagnostic, medical "
    "or treatment service and cannot help in an emergency. If you might be in danger, contact "
    "your local emergency services."
)


def get_client() -> MitraClient:
    if "client" not in st.session_state:
        st.session_state.client = MitraClient.from_url(
            os.environ.get("MITRA_API_URL", "http://localhost:8000")
        )
    client: MitraClient = st.session_state.client
    return client


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            cite = c.get("citation") or {}
            locator = c.get("locator") or {}
            title = cite.get("title") or c.get("title") or c.get("source_id", "source")
            section = locator.get("heading_text") if isinstance(locator, dict) else None
            url = cite.get("url") or c.get("url") or ""
            publisher = cite.get("publisher", "")
            heading = f"**[{c.get('marker')}] {section or title}**"
            detail = " · ".join(x for x in (title if section else "", publisher) if x)
            st.markdown(heading + (f"  \n{detail}" if detail else ""))
            if url:
                st.caption(url)


def render_reply(reply: dict[str, Any]) -> None:
    meta = reply.get("metadata") or reply
    kind = meta.get("kind", "agents")
    if kind in KIND_BANNER:
        level, text = KIND_BANNER[kind]
        getattr(st, level)(text)
    st.markdown(format_reply(reply.get("reply_text") or reply.get("text", "")))
    render_citations(list(meta.get("citations") or []))
    evidence = meta.get("evidence") or {}
    if evidence.get("dense_status") == "unavailable":
        st.caption("Vector search was unavailable for this answer; keyword search was used.")
    caption = describe_agents(meta.get("agent_sources") or {})
    if caption:
        st.caption(caption)


def start_session(client: MitraClient) -> None:
    try:
        st.session_state.session_id = client.create_session()["session_id"]
        st.session_state.history = []
    except ApiError as err:
        st.session_state.session_id = None
        st.session_state.history = []
        st.session_state.notice = friendly_error(err)


def load_session(client: MitraClient, session_id: str) -> None:
    try:
        messages = client.messages(session_id)
    except ApiError as err:
        st.session_state.notice = friendly_error(err)
        return
    st.session_state.session_id = session_id
    st.session_state.history = [
        {"role": m["role"], "text": m["text"], "metadata": m.get("metadata")} for m in messages
    ]


def sidebar(client: MitraClient) -> None:
    with st.sidebar:
        st.header("MITRA")
        if st.button("New conversation", use_container_width=True, type="primary"):
            start_session(client)
        try:
            health = client.health()
            storage = health.get("storage", {})
            st.session_state.demo_mode = bool(health.get("demo_mode"))
            st.caption(
                f"API: {health.get('status', '?')} · storage: {storage.get('status', '?')}"
                + (" · vector search ready" if health.get("vector_store_ready") else "")
            )
        except ApiError as err:
            st.error(friendly_error(err))
            return
        try:
            sessions = client.list_sessions()
        except ApiError:
            sessions = []
        if sessions:
            st.subheader("History")
            for s in sessions:
                current = s["session_id"] == st.session_state.get("session_id")
                label = f"{s.get('title', 'Conversation')} ({s.get('message_count', 0)})"
                if st.button(
                    label,
                    key=f"s-{s['session_id']}",
                    use_container_width=True,
                    type="secondary",
                    disabled=current,
                ):
                    load_session(client, s["session_id"])
            if st.session_state.get("session_id") and st.button(
                "Delete this conversation", use_container_width=True
            ):
                try:
                    client.delete_session(st.session_state.session_id)
                except ApiError as err:
                    st.session_state.notice = friendly_error(err)
                st.session_state.session_id = None
                st.session_state.history = []
                st.rerun()


def main() -> None:
    st.set_page_config(page_title="MITRA", page_icon="🌱")
    st.title("MITRA")
    st.caption("Wellness-support assistant: emotion reflection, coping ideas, cited resources")
    client = get_client()
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("session_id", None)
    sidebar(client)
    st.info(DISCLAIMER)
    if st.session_state.get("demo_mode"):
        st.warning(
            "Demo mode: answers draw on 13 **synthetic** sample resources written for testing, "
            "not on real clinical material."
        )
    if st.session_state.get("notice"):
        st.warning(st.session_state.pop("notice"))
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "assistant":
                render_reply({"text": turn["text"], "metadata": turn.get("metadata") or {}})
            else:
                st.markdown(turn["text"])
    prompt = st.chat_input("How are you feeling today?")
    if not prompt:
        return
    if st.session_state.session_id is None:
        start_session(client)
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("MITRA is thinking…"):
        try:
            reply = client.respond(prompt, st.session_state.session_id)
        except ApiError as err:
            st.error(friendly_error(err))
            return
        render_reply(reply)
    st.session_state.history.append(
        {"role": "assistant", "text": reply["reply_text"], "metadata": reply}
    )
    st.rerun()  # redraw so the sidebar history includes this conversation


main()
