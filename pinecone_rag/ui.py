from pathlib import Path
import hashlib
import json
import tempfile

import streamlit as st
from pypdf import PdfReader

from rag_pipeline import (
    OllamaError,
    create_index,
    get_embeddings,
    load_and_chunk,
    query_rag,
    upsert_vectors,
)


st.set_page_config(
    page_title="Pinecone RAG Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_TEXT_FILE = BASE_DIR / ".uploaded_document.txt"
INDEX_CACHE_FILE = BASE_DIR / ".index_cache.json"


@st.cache_resource
def get_index():
    """Create or get the vector index once per app session."""
    return create_index()


def _extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from an uploaded PDF file."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
        temp_pdf.write(uploaded_file.getbuffer())
        temp_pdf_path = temp_pdf.name

    reader = PdfReader(temp_pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_index_cache() -> dict:
    if not INDEX_CACHE_FILE.exists():
        return {}
    try:
        with open(INDEX_CACHE_FILE, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_index_cache(cache: dict):
    with open(INDEX_CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def _ingest_document(index, file_path: Path, source_name: str):
    """Ingest a document and replace vectors belonging to that source."""
    chunks = load_and_chunk(str(file_path))
    embeddings = get_embeddings(chunks)

    # Replace the source vectors if they already exist.
    index.delete(filter={"source": {"$eq": source_name}})
    upsert_vectors(index, chunks, embeddings, source_name)


def _render_document_preview(text: str):
    """Render paragraph-by-paragraph document view."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        st.warning("No paragraph available in the active document.")
        return

    for i, para in enumerate(paragraphs, start=1):
        with st.expander(f"Paragraph {i}", expanded=(i == 1)):
            st.write(para)
        if i != len(paragraphs):
            st.divider()


@st.dialog("📄 Document viewer")
def _show_document_modal(text: str, source_name: str):
    st.caption(f"Source: {source_name}")
    _render_document_preview(text)


st.title("🤖 Pinecone RAG Q&A")
st.caption("Ask questions against your indexed document using local embeddings and Ollama.")

st.markdown(
    """
    <style>
    [data-testid="stHeader"] {
        display: none;
    }
    [data-testid="stToolbar"] {
        display: none;
    }
    #MainMenu {
        visibility: hidden;
    }
    .block-container {
        max-width: 1200px;
        padding-top: 1.8rem;
    }
    .muted-label {
        color: #64748B;
        font-size: 0.85rem;
        margin-bottom: 0.35rem;
    }
    .chip-row {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
        margin: 8px 0 10px 0;
    }
    .chip {
        border: 1px solid rgba(148, 163, 184, 0.35);
        color: inherit;
        background: rgba(148, 163, 184, 0.12);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.76rem;
        font-weight: 500;
    }
    .toolbar-wrap {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 12px;
        padding: 10px;
        background: transparent;
        margin: 6px 0 12px 0;
    }
    .settings-panel {
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 12px;
        padding: 14px 12px 8px 12px;
        margin-top: 44px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

main_col, settings_col = st.columns([2.2, 1], gap="large")

with st.sidebar:
    st.header("Document")
    view_document = st.button("👀 View document", use_container_width=True)

    with st.popover("📎 Upload PDF", use_container_width=True):
        st.caption("Upload a PDF to set the active document")
        pending_pdf = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            label_visibility="collapsed",
            key="toolbar_pdf_upload",
        )
        if pending_pdf is not None:
            st.session_state.pending_upload = pending_pdf
            st.caption(f"Selected: {pending_pdf.name}")
        apply_col, close_col = st.columns(2)
        with apply_col:
            apply_upload = st.button("Use this PDF", use_container_width=True, type="primary")
        with close_col:
            close_upload = st.button("Close", use_container_width=True)

    clear_chat = st.button("🧹 Clear chat", use_container_width=True)

    st.divider()
    st.subheader("Quick prompts")
    if st.button("What is this document about?", use_container_width=True):
        st.session_state.prefill_question = "What is this document about?"
    if st.button("Summarize key points", use_container_width=True):
        st.session_state.prefill_question = "Summarize the key points from this document."
    if st.button("Give important entities", use_container_width=True):
        st.session_state.prefill_question = "List the important entities mentioned in this document."

    st.caption("Sidebar hidden? Use the top-left ☰ to toggle it.")

with settings_col:
    st.markdown("<div class='settings-panel'>", unsafe_allow_html=True)
    st.subheader("Settings")
    top_k = st.slider("Top K", min_value=1, max_value=10, value=3)
    similarity_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
    )
    max_context_tokens = st.slider(
        "Max context tokens",
        min_value=256,
        max_value=4096,
        value=2048,
        step=256,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with st.spinner("Initializing RAG pipeline..."):
    index = get_index()

if "active_source" not in st.session_state:
    st.session_state.active_source = None

if "active_text" not in st.session_state:
    st.session_state.active_text = ""

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = _load_index_cache()

if "last_uploaded_signature" not in st.session_state:
    st.session_state.last_uploaded_signature = None

if "pending_upload" not in st.session_state:
    st.session_state.pending_upload = None

with main_col:
    st.caption("Upload a PDF, view it in a modal, and ask grounded questions.")

    if not st.session_state.active_source:
        st.info("Please upload a PDF to start chatting.")

    doc_words = len(st.session_state.active_text.split()) if st.session_state.active_text else 0
    doc_chars = len(st.session_state.active_text) if st.session_state.active_text else 0

    st.markdown(
            f"""
            <div class="chip-row">
                <span class="chip">Source: {st.session_state.active_source or 'No document uploaded'}</span>
                <span class="chip">Words: {doc_words}</span>
                <span class="chip">Characters: {doc_chars}</span>
            </div>
            """,
            unsafe_allow_html=True,
    )

    if not st.session_state.get("history"):
        st.caption("Start by asking a question in the chat box below.")

if view_document:
    if st.session_state.active_source and st.session_state.active_text:
        _show_document_modal(st.session_state.active_text, st.session_state.active_source)
    else:
        st.warning("No active document. Upload a PDF first.")

if "close_upload" in locals() and close_upload:
    st.session_state.pending_upload = None
    st.info("Upload dialog closed.")

if apply_upload and st.session_state.pending_upload is not None:
    uploaded_pdf = st.session_state.pending_upload
    try:
        extracted_text = _extract_text_from_pdf(uploaded_pdf)
        if not extracted_text:
            st.error("Could not extract text from the uploaded PDF.")
        else:
            source_name = uploaded_pdf.name
            doc_hash = _hash_text(extracted_text)

            if st.session_state.indexed_docs.get(source_name) == doc_hash:
                st.session_state.active_source = source_name
                st.session_state.active_text = extracted_text
                st.session_state.pending_upload = None
                st.success(f"Uploaded document already exists. Reusing: {source_name}")
            else:
                with open(UPLOAD_TEXT_FILE, "w") as f:
                    f.write(extracted_text)

                with st.spinner("Uploading document..."):
                    _ingest_document(index, UPLOAD_TEXT_FILE, source_name)

                st.session_state.active_source = source_name
                st.session_state.active_text = extracted_text
                st.session_state.last_uploaded_signature = (uploaded_pdf.name, uploaded_pdf.size)
                st.session_state.indexed_docs[source_name] = doc_hash
                _save_index_cache(st.session_state.indexed_docs)
                st.session_state.pending_upload = None
                st.success(f"Uploaded document: {source_name}")
    except Exception as exc:
        st.error(f"Failed to process uploaded PDF: {exc}")

if "history" not in st.session_state:
    st.session_state.history = []

if clear_chat:
    st.session_state.history = []
    st.success("Conversation cleared")

with main_col:
    if st.session_state.history:
        st.subheader("Conversation")
        for item in st.session_state.history:
            with st.chat_message("user"):
                st.markdown(item["question"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])

    chat_placeholder = st.session_state.pop("prefill_question", "")
    question = st.chat_input(
        "Ask a question about the current document...",
        disabled=not bool(st.session_state.active_source),
    )
    if not question and chat_placeholder:
        question = chat_placeholder

if question:
    if not st.session_state.active_source:
        st.warning("Upload a PDF first.")
        st.stop()

    st.session_state.history.append({"question": question, "answer": "..."})
    try:
        with st.spinner("Thinking..."):
            answer = query_rag(
                index=index,
                question=question.strip(),
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                max_context_tokens=max_context_tokens,
                source_filter=st.session_state.active_source,
            )
    except OllamaError as exc:
        st.session_state.history[-1]["answer"] = str(exc)
    else:
        st.session_state.history[-1]["answer"] = answer
    st.rerun()
