"""Streamlit frontend for the ResearchMind FastAPI service."""

from __future__ import annotations

import hashlib
import logging

import streamlit as st

from app.api_client import APIClientError, ResearchMindAPIClient
from src.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

st.set_page_config(
    page_title=settings.app_name,
    page_icon=":material/auto_awesome:",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def _api_client() -> ResearchMindAPIClient:
    """Share a configured HTTP client while keeping processing in FastAPI."""

    return ResearchMindAPIClient(
        settings.streamlit_api_base_url,
        settings.streamlit_request_timeout_seconds,
    )


def _init_state() -> None:
    st.session_state.setdefault("researchmind_uploads", [])
    st.session_state.setdefault("researchmind_messages", [])
    st.session_state.setdefault("researchmind_upload_hashes", set())


def _upload_panel(client: ResearchMindAPIClient) -> None:
    st.subheader("Add research papers", anchor=False)
    st.caption("Upload PDF papers to build your searchable research library.")
    uploads = st.file_uploader(
        "Choose one or more PDF files",
        type=list(settings.file_extensions),
        accept_multiple_files=True,
        max_upload_size=max(1, settings.upload_max_size_bytes // (1024 * 1024)),
        key="researchmind_pdf_uploads",
        help="PDF files are validated and indexed by the ResearchMind backend.",
    )
    if not uploads:
        return
    unseen = []
    for upload in uploads:
        content = upload.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        if digest not in st.session_state["researchmind_upload_hashes"]:
            unseen.append((upload, content, digest))
    if not unseen:
        st.info("These papers have already been submitted in this session.")
        return
    with st.status("Sending papers to ResearchMind…", expanded=True) as status:
        outcomes: list[dict[str, str | int]] = []
        refresh_library = False
        for upload, content, digest in unseen:
            try:
                result = client.upload_pdf(upload.name, content)
                st.session_state["researchmind_upload_hashes"].add(digest)
                refresh_library = True
                outcomes.append(
                    {
                        "filename": str(result["filename"]),
                        "status": str(result["status"]),
                        "message": str(result["message"]),
                        "chunk_count": int(result["chunk_count"]),
                    }
                )
                if result["status"] == "success":
                    st.success(f"{result['filename']}: {result['message']}")
                elif result["status"] == "warning":
                    st.warning(f"{result['filename']}: {result['message']}")
                else:
                    st.info(f"{result['filename']}: {result['message']}")
            except APIClientError as exc:
                logger.warning(
                    "PDF upload request failed (status=%s, request_id=%s)",
                    exc.status_code,
                    exc.request_id,
                )
                if exc.status_code is not None and 400 <= exc.status_code < 500:
                    st.session_state["researchmind_upload_hashes"].add(digest)
                    refresh_library = True
                st.error(f"{upload.name}: {exc}")
                outcomes.append(
                    {
                        "filename": upload.name,
                        "status": "error",
                        "message": str(exc),
                        "chunk_count": 0,
                    }
                )
        st.session_state["researchmind_uploads"].extend(outcomes)
        status.update(
            label="Upload requests finished", state="complete", expanded=False
        )
    if refresh_library:
        st.rerun()


def _render_sources(sources: list[dict[str, object]]) -> None:
    for source in sources:
        filename = source.get("filename") or "Source document"
        page = source.get("page_number")
        title = f"{filename}" + (f" · page {page}" if page else "")
        with st.expander(title):
            st.caption(f"Chunk `{str(source['chunk_id'])[:12]}`")
            st.write(source.get("text") or "Source text unavailable.")


def _chat_panel(client: ResearchMindAPIClient) -> None:
    st.subheader("Ask your research library", anchor=False)
    st.caption(
        "Answers are generated through the research workflow and grounded in retrieved passages."
    )
    for message in st.session_state["researchmind_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    question = st.chat_input(
        "Ask a question about your PDFs", key="researchmind_question"
    )
    if not question:
        return
    normalized = question.strip()
    if not normalized:
        st.warning("Enter a question to search your research library.")
        return
    st.session_state["researchmind_messages"].append(
        {"role": "user", "content": normalized}
    )
    with st.chat_message("user"):
        st.markdown(normalized)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching sources and preparing an answer…"):
                result = client.query(normalized)
            st.markdown(result["answer"])
            sources = result.get("sources", [])
            _render_sources(sources)
            st.session_state["researchmind_messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": sources,
                }
            )
        except APIClientError as exc:
            logger.warning(
                "Research query request failed (status=%s, request_id=%s)",
                exc.status_code,
                exc.request_id,
            )
            message = str(exc)
            st.error(message)
            st.session_state["researchmind_messages"].append(
                {"role": "assistant", "content": message, "sources": []}
            )


def main() -> None:
    """Render library summary, PDF uploads, and the session research chat."""

    _init_state()
    st.title(settings.app_name, anchor=False)
    st.write("A source-grounded workspace for exploring your research papers.")
    client = _api_client()
    try:
        collection = client.documents()
    except APIClientError as exc:
        logger.warning(
            "Could not load backend collection summary (status=%s, request_id=%s)",
            exc.status_code,
            exc.request_id,
        )
        st.error(f"ResearchMind backend unavailable: {exc}")
        return

    metrics = st.columns(3)
    metrics[0].metric("Indexed chunks", collection["record_count"])
    metrics[1].metric("Collection", collection["collection_name"])
    metrics[2].metric(
        "Papers this session", len(st.session_state["researchmind_uploads"])
    )

    upload_tab, ask_tab, library_tab = st.tabs(
        ["Add papers", "Ask", "Library activity"]
    )
    with upload_tab:
        _upload_panel(client)
    with ask_tab:
        _chat_panel(client)
    with library_tab:
        st.subheader("Recent uploads", anchor=False)
        if not st.session_state["researchmind_uploads"]:
            st.info("Uploaded paper activity will appear here.")
        else:
            st.dataframe(
                st.session_state["researchmind_uploads"],
                use_container_width=True,
                hide_index=True,
            )
        st.subheader("Research conversation", anchor=False)
        if not st.session_state["researchmind_messages"]:
            st.info("Questions and cited answers stay in this browser session.")
        else:
            st.caption(
                f"{len(st.session_state['researchmind_messages']) // 2} question(s) this session"
            )


main()
