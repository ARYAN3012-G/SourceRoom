"""
app.py — Streamlit Web Interface for Multi-PDF RAG Chat
=======================================================

This is the main entry point. It creates the web UI where users can:
1. Upload PDF and TXT documents
2. Configure RAG parameters (chunk size, overlap, top-k)
3. Ask questions about their documents
4. See AI-generated answers with source citations

Run with: streamlit run app.py
"""

import streamlit as st

from src.config import Config, load_config, validate_config
from src.rag_chain import process_documents, query_rag, get_llm
from src.embeddings import get_embedding_model
from src.vector_store import load_vector_store, delete_vector_store


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Multi-PDF RAG Chat",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Session State Initialization
# =============================================================================
# Streamlit reruns the entire script on every interaction.
# Session state persists data across reruns.

def init_session_state():
    """Initialize all session state variables on first run."""
    defaults = {
        "chat_history": [],       # List of {"role": "user"|"assistant", "content": "..."}
        "vector_store": None,     # FAISS index (in-memory)
        "documents_loaded": False,
        "uploaded_files_info": [], # Track uploaded file names
        "processing": False,
        "chunk_size": 800,
        "chunk_overlap": 150,
        "top_k": 4,
        "enable_multi_hop": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# =============================================================================
# Load Configuration
# =============================================================================

config = load_config()


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.title("📚 Document Manager")
    st.markdown("---")

    # --- API Key Status ---
    if config.gemini_api_key:
        st.success("✅ Gemini API key loaded")
    else:
        st.error("❌ Gemini API key missing")
        st.info(
            "Set `GEMINI_API_KEY` in your `.env` file or Streamlit Secrets. "
            "Get a key at [Google AI Studio](https://aistudio.google.com/apikey)."
        )

    st.markdown(f"**Model:** `{config.gemini_model}`")
    st.markdown("---")

    # --- File Upload ---
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload one or more PDF/TXT files to chat with.",
    )

    # --- Process Documents Button ---
    if uploaded_files:
        if st.button("🔄 Process Documents", type="primary", use_container_width=True):
            # Validate config before processing
            errors = validate_config(config)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                st.session_state.processing = True

                # Apply sidebar settings to config
                config.chunk_size = st.session_state.chunk_size
                config.chunk_overlap = st.session_state.chunk_overlap
                config.top_k = st.session_state.top_k

                # Prepare files as (bytes, filename) tuples
                files = []
                for f in uploaded_files:
                    files.append((f.read(), f.name))
                    f.seek(0)  # Reset for potential re-read

                # Run the ingestion pipeline with progress
                with st.status("Processing documents...", expanded=True) as status:
                    st.write("📖 Loading documents...")
                    st.write("✂️ Chunking text...")
                    st.write("🧮 Generating embeddings (local)...")
                    st.write("📊 Building FAISS index...")

                    vector_store, errs, num_docs, num_chunks = process_documents(
                        files, config
                    )

                    if vector_store:
                        st.session_state.vector_store = vector_store
                        st.session_state.documents_loaded = True
                        st.session_state.uploaded_files_info = [
                            f.name for f in uploaded_files
                        ]
                        status.update(
                            label=f"✅ Processed {num_docs} pages → {num_chunks} chunks",
                            state="complete",
                        )
                    else:
                        status.update(label="❌ Processing failed", state="error")

                    for err in errs:
                        st.warning(f"⚠️ {err}")

                st.session_state.processing = False

    st.markdown("---")

    # --- Uploaded Documents List ---
    if st.session_state.uploaded_files_info:
        st.subheader("📋 Loaded Documents")
        for fname in st.session_state.uploaded_files_info:
            icon = "📄" if fname.endswith(".pdf") else "📝"
            st.markdown(f"{icon} {fname}")

        st.markdown("---")

    # --- Clear Documents ---
    if st.session_state.documents_loaded:
        if st.button("🗑️ Clear All Documents", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.documents_loaded = False
            st.session_state.uploaded_files_info = []
            st.session_state.chat_history = []
            try:
                delete_vector_store(config)
            except Exception:
                pass
            st.rerun()

    st.markdown("---")

    # --- RAG Settings ---
    st.subheader("⚙️ RAG Settings")

    st.session_state.chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=200,
        max_value=2000,
        value=st.session_state.chunk_size,
        step=100,
        help="Max characters per text chunk. Larger = more context per chunk, "
             "smaller = more precise retrieval.",
    )

    st.session_state.chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=500,
        value=st.session_state.chunk_overlap,
        step=50,
        help="Overlap between consecutive chunks. Prevents information loss "
             "at chunk boundaries.",
    )

    st.session_state.top_k = st.slider(
        "Top-K Results",
        min_value=1,
        max_value=10,
        value=st.session_state.top_k,
        help="Number of most relevant chunks to retrieve. Higher = more context "
             "but potentially more noise.",
    )

    st.session_state.enable_multi_hop = st.checkbox(
        "🔗 Enable Multi-Hop Retrieval",
        value=st.session_state.enable_multi_hop,
        help="Decompose complex questions into sub-questions for better "
             "multi-document answers. Uses an extra LLM call.",
    )

    st.markdown("---")

    # --- Clear Chat ---
    if st.session_state.chat_history:
        if st.button("💬 Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# =============================================================================
# Main Chat Area
# =============================================================================

st.title("📚 Multi-PDF RAG Chat")
st.markdown(
    "Upload PDF or TXT documents and ask questions. "
    "Answers are grounded in your documents using RAG "
    "(Retrieval-Augmented Generation)."
)

# --- Display Chat History ---
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Display sources for assistant messages
        if msg["role"] == "assistant" and "sources" in msg:
            if msg["sources"]:
                with st.expander("📎 Sources", expanded=False):
                    for src in msg["sources"]:
                        icon = "📄" if src["type"] == "pdf" else "📝"
                        st.markdown(
                            f"{icon} **{src['source']}** — Page {src['page']}"
                        )

# --- Chat Input ---
if prompt := st.chat_input("Ask a question about your documents..."):
    # Validate before querying
    if not config.gemini_api_key:
        st.error(
            "⚠️ Please set your Gemini API key in `.env` or Streamlit Secrets."
        )
    elif not st.session_state.documents_loaded:
        st.warning(
            "📤 Please upload and process documents first using the sidebar."
        )
    else:
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Add to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt,
        })

        # Update config with current sidebar settings
        config.top_k = st.session_state.top_k
        config.chunk_size = st.session_state.chunk_size
        config.chunk_overlap = st.session_state.chunk_overlap

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents & generating answer..."):
                try:
                    result = query_rag(
                        question=prompt,
                        vector_store=st.session_state.vector_store,
                        config=config,
                        chat_history=st.session_state.chat_history[:-1],
                        enable_multi_hop=st.session_state.enable_multi_hop,
                    )

                    # Display answer
                    st.markdown(result["answer"])

                    # Display sources
                    sources = result.get("sources", [])
                    if sources:
                        with st.expander("📎 Sources", expanded=True):
                            for src in sources:
                                icon = "📄" if src["type"] == "pdf" else "📝"
                                st.markdown(
                                    f"{icon} **{src['source']}** — Page {src['page']}"
                                )

                    # Save to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": sources,
                    })

                except Exception as e:
                    error_msg = f"⚠️ An error occurred: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": [],
                    })

# --- Empty State ---
if not st.session_state.chat_history and not st.session_state.documents_loaded:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 1️⃣ Upload")
        st.markdown("Upload PDF or TXT files using the sidebar.")

    with col2:
        st.markdown("### 2️⃣ Process")
        st.markdown("Click 'Process Documents' to build the search index.")

    with col3:
        st.markdown("### 3️⃣ Ask")
        st.markdown("Type your questions in the chat box below.")

    st.markdown("---")
    st.markdown("#### 💡 Example Questions")
    st.markdown(
        "- *What dataset was used in the study?*\n"
        "- *What is the spatial resolution of Sentinel-2?*\n"
        "- *Compare the methods used in Paper A and Paper B.*\n"
        "- *What were the key findings?*"
    )
