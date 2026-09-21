"""
rag_chain.py — RAG Pipeline Orchestration
==========================================

WHAT IT DOES:
    Orchestrates the entire RAG (Retrieval-Augmented Generation) pipeline:
    chunking → embedding → indexing → retrieval → prompt construction →
    LLM generation → source citations.

    This module is the central coordinator that connects all other modules.

WHY IT'S NEEDED:
    Each module (loader, embeddings, vector store, retriever, prompts) handles
    one responsibility. This module wires them together into a working pipeline.
    Separating orchestration from implementation keeps each module testable
    and replaceable independently.

HOW THE RAG PIPELINE WORKS:
    Document Ingestion (offline, when user uploads):
        1. Load PDFs/TXTs → raw text with metadata
        2. Chunk text → smaller passages with preserved metadata
        3. Embed chunks → 384-dim vectors (local, free)
        4. Index vectors → FAISS for fast similarity search

    Query Processing (online, when user asks):
        1. Contextualize query → resolve pronouns using chat history
        2. Embed query → same 384-dim space as documents
        3. Search FAISS → top-k most similar chunks
        4. Build prompt → system instructions + context + history + question
        5. Call Gemini → generate grounded answer
        6. Extract citations → show sources below the answer

INPUT:
    - For ingestion: uploaded file bytes + filenames
    - For querying: user question + chat history + FAISS index

OUTPUT:
    - For ingestion: FAISS vector store (stored in session state)
    - For querying: answer text + source citations

CONNECTS TO: All other src modules; called by app.py
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

from src.config import Config
from src.document_loader import load_multiple_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store, save_vector_store
from src.retriever import (
    retrieve_documents,
    format_retrieved_context,
    extract_source_citations,
)
from src.prompts import build_rag_prompt, format_chat_history, DECOMPOSITION_PROMPT


def chunk_documents(
    documents: list[Document],
    config: Config,
) -> list[Document]:
    """
    Split documents into smaller chunks for embedding and retrieval.

    WHY CHUNKING?
        - LLMs have token limits; we can't send entire documents
        - Smaller chunks give more precise retrieval (less noise)
        - Embeddings capture meaning better for focused passages

    WHY RecursiveCharacterTextSplitter?
        It tries to split on natural boundaries in this order:
        1. Double newline (paragraph break)
        2. Single newline
        3. Sentence-ending punctuation (. ! ?)
        4. Space (word boundary)
        5. Character (last resort)
        This preserves semantic coherence within chunks.

    WHY OVERLAP?
        If a key sentence spans the boundary between chunk N and chunk N+1,
        without overlap it would be split across two chunks and neither
        chunk would have the complete information. With overlap, chunk N+1
        starts a bit before where chunk N ends, ensuring boundary sentences
        appear in at least one complete chunk.

    Args:
        documents: Raw documents from the loader
        config: Contains chunk_size and chunk_overlap settings

    Returns:
        List of chunked Documents with preserved metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        # These separators define the hierarchy of split points.
        # The splitter tries them in order, preferring to split on
        # paragraph boundaries over mid-sentence.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)
    return chunks


def get_llm(config: Config) -> ChatGoogleGenerativeAI:
    """
    Initialize the Gemini LLM client.

    We use ChatGoogleGenerativeAI from langchain_google_genai, which
    provides a LangChain-compatible wrapper around the Gemini API.

    The temperature is set low (0.3) because RAG answers should be
    factual and grounded, not creative.

    Args:
        config: Contains API key, model name, and temperature

    Returns:
        A configured Gemini LLM instance
    """
    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.gemini_api_key,
        temperature=config.temperature,
        convert_system_message_to_human=True,
    )


def process_documents(
    files: list[tuple[bytes, str]],
    config: Config,
) -> tuple[object, list[str], int, int]:
    """
    Complete document ingestion pipeline: load → chunk → embed → index.

    This is called when the user uploads documents. It processes all files
    and builds a searchable FAISS index.

    Args:
        files: List of (file_bytes, filename) tuples from Streamlit uploader
        config: Application configuration

    Returns:
        Tuple of:
        - FAISS vector store (or None if all files failed)
        - List of error messages for failed files
        - Number of documents loaded
        - Number of chunks created
    """
    # Step 1: Load all documents, collecting errors
    documents, errors = load_multiple_documents(files)

    if not documents:
        return None, errors or ["No documents could be loaded."], 0, 0

    # Step 2: Chunk the documents
    chunks = chunk_documents(documents, config)

    if not chunks:
        return None, ["Documents were loaded but produced no text chunks."], 0, 0

    # Step 3: Create embedding model (local, free)
    embedding_model = get_embedding_model(config)

    # Step 4: Build FAISS index from chunks
    vector_store = create_vector_store(chunks, embedding_model)

    # Step 5: Save index to disk (optional persistence)
    try:
        save_vector_store(vector_store, config)
    except Exception:
        pass  # Saving is optional; in-memory index still works

    return vector_store, errors, len(documents), len(chunks)


def _decompose_question(question: str, llm) -> list[str]:
    """
    Break a complex multi-hop question into simpler sub-questions.

    For example:
    "Which dataset was used in Paper A, and how does its resolution
     compare with Paper B's dataset?"
    →
    1. "What dataset was used in Paper A?"
    2. "What dataset was used in Paper B?"
    3. "What are the spatial resolutions of these datasets?"

    This enables multi-hop retrieval: each sub-question retrieves
    different chunks, and the combined evidence answers the full question.

    Args:
        question: The complex user question
        llm: Gemini LLM for decomposition

    Returns:
        List of sub-questions, or [question] if decomposition fails
    """
    try:
        prompt = DECOMPOSITION_PROMPT.format(question=question)
        response = llm.invoke(prompt)
        lines = response.content.strip().split("\n")

        # Parse numbered sub-questions
        sub_questions = []
        for line in lines:
            # Remove numbering like "1. " or "1) "
            cleaned = line.strip().lstrip("0123456789.)- ").strip()
            if cleaned:
                sub_questions.append(cleaned)

        return sub_questions if sub_questions else [question]
    except Exception:
        return [question]


def query_rag(
    question: str,
    vector_store,
    config: Config,
    chat_history: list[dict[str, str]] | None = None,
    enable_multi_hop: bool = False,
) -> dict:
    """
    Complete RAG query pipeline: contextualize → retrieve → prompt → generate.

    This is called for every user message. It orchestrates the full
    retrieval-augmented generation process.

    Args:
        question: The user's question
        vector_store: FAISS index with document embeddings
        config: Application configuration
        chat_history: Previous conversation for context
        enable_multi_hop: Whether to decompose complex questions

    Returns:
        Dict with:
        - "answer": The LLM's response text
        - "sources": List of source citation dicts
        - "retrieved_docs": The raw retrieved Documents (for debugging)
    """
    llm = get_llm(config)

    # --- Multi-hop retrieval (optional) ---
    # For complex questions, decompose into sub-questions and retrieve
    # evidence for each one, then combine all evidence.
    if enable_multi_hop:
        sub_questions = _decompose_question(question, llm)

        if len(sub_questions) > 1:
            # Retrieve for each sub-question
            all_docs = []
            for sub_q in sub_questions:
                docs = retrieve_documents(
                    vector_store=vector_store,
                    query=sub_q,
                    config=config,
                    chat_history=chat_history,
                    llm=llm,
                )
                all_docs.extend(docs)

            # Deduplicate across sub-question results
            seen_keys = set()
            unique_docs = []
            for doc in all_docs:
                key = (
                    doc.metadata.get("source", ""),
                    doc.metadata.get("page", 0),
                    doc.page_content[:100],
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_docs.append(doc)

            retrieved_docs = unique_docs
        else:
            # Single question, normal retrieval
            retrieved_docs = retrieve_documents(
                vector_store=vector_store,
                query=question,
                config=config,
                chat_history=chat_history,
                llm=llm,
            )
    else:
        # --- Standard single-query retrieval ---
        retrieved_docs = retrieve_documents(
            vector_store=vector_store,
            query=question,
            config=config,
            chat_history=chat_history,
            llm=llm,
        )

    # --- Build the prompt ---
    context = format_retrieved_context(retrieved_docs)
    history_str = format_chat_history(chat_history or [])
    prompt = build_rag_prompt(
        context=context,
        question=question,
        chat_history=history_str,
    )

    # --- Generate answer with Gemini ---
    try:
        response = llm.invoke(prompt)
        answer = response.content
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "rate" in error_msg.lower():
            answer = (
                "⚠️ Rate limit reached. Please wait a moment and try again. "
                "The free Gemini API tier has usage limits."
            )
        elif "401" in error_msg or "403" in error_msg or "invalid" in error_msg.lower():
            answer = (
                "⚠️ Invalid API key. Please check your Gemini API key "
                "in the .env file or Streamlit Secrets."
            )
        else:
            answer = f"⚠️ Error generating response: {error_msg}"

    # --- Extract source citations ---
    sources = extract_source_citations(retrieved_docs)

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_docs": retrieved_docs,
    }
