from pathlib import Path

import streamlit as st

from rag_pipeline import (
    OllamaError,
    create_index,
    get_embeddings,
    load_and_chunk,
    query_rag,
    upsert_vectors,
)


st.set_page_config(page_title="Pinecone RAG Chat", page_icon="🤖", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = BASE_DIR / "sample.txt"


@st.cache_resource
def initialize_pipeline(sample_file: str):
    """Create/get index and ingest the sample document once per app session."""
    index = create_index()
    chunks = load_and_chunk(sample_file)
    embeddings = get_embeddings(chunks)
    upsert_vectors(index, chunks, embeddings, Path(sample_file).name)

    return index


st.title("🤖 Pinecone RAG Q&A")
st.caption("Ask questions against your indexed document using local embeddings and Ollama.")

if not SAMPLE_FILE.exists():
    st.error(f"sample.txt not found at: {SAMPLE_FILE}")
    st.stop()

with st.sidebar:
    st.header("Settings")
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

with st.spinner("Initializing RAG pipeline..."):
    index = initialize_pipeline(str(SAMPLE_FILE))

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Enter your question", placeholder="ask your question here...")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Thinking..."):
                answer = query_rag(
                    index=index,
                    question=question.strip(),
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    max_context_tokens=max_context_tokens,
                    source_filter=SAMPLE_FILE.name,
                )
        except OllamaError as exc:
            st.error(str(exc))
        else:
            st.session_state.history.append({"question": question.strip(), "answer": answer})

if st.session_state.history:
    st.subheader("Conversation")
    for item in reversed(st.session_state.history):
        st.markdown(f"**You:** {item['question']}")
        st.markdown(f"**Assistant:** {item['answer']}")
        st.divider()
