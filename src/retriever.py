"""
retriever.py — Document Retrieval and Query Processing
======================================================

WHAT IT DOES:
    Takes a user's question, optionally contextualizes it using conversation
    history, retrieves the most relevant document chunks from FAISS, and
    formats the results for the RAG chain.

WHY IT'S NEEDED:
    This is the "R" in RAG — Retrieval. Without it, the LLM would have
    to hallucinate answers. The retriever ensures the LLM only sees
    relevant document content, grounding its responses in actual evidence.

    The contextualization step is critical for conversational RAG:
    when a user asks "What was its resolution?", the retriever needs to
    understand that "its" refers to a dataset mentioned earlier. We
    rephrase the question using conversation history so the vector
    search finds the right chunks.

HOW IT WORKS:
    1. Contextualize: Use conversation history to expand ambiguous queries
       e.g., "What was its resolution?" → "What was the spatial resolution
       of the Sentinel-2 dataset used in Paper A?"
    2. Retrieve: Embed the (contextualized) query and search FAISS
    3. Deduplicate: Remove duplicate chunks from overlapping retrieval
    4. Format: Structure results with source citations

INPUT:  User question + conversation history + FAISS vector store
OUTPUT: Retrieved document chunks with metadata for the RAG chain

CONNECTS TO:
    - vector_store.py (performs the actual similarity search)
    - rag_chain.py (consumes retrieved chunks to generate answers)
"""

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from src.config import Config


def contextualize_query(
    query: str,
    chat_history: list[dict[str, str]],
    llm=None,
) -> str:
    """
    Rephrase a follow-up question into a standalone query using chat history.

    WHY: Vector search works on individual queries. If the user asks
    "What about its accuracy?", FAISS has no idea what "its" refers to.
    By rephrasing with history context, we get a query like
    "What is the accuracy of the ResNet model discussed in paper1.pdf?"
    which retrieves the right chunks.

    HOW: We send the conversation history + current question to the LLM
    and ask it to produce a standalone, search-friendly question.
    If no LLM is available or no history exists, we return the original query.

    Args:
        query: The user's current question
        chat_history: List of {"role": "user"|"assistant", "content": "..."} dicts
        llm: Optional LLM for rephrasing (Gemini)

    Returns:
        A standalone, search-optimized version of the query
    """
    # No history or no LLM → use the original query
    if not chat_history or llm is None:
        return query

    # Only use recent history (last 6 messages = 3 exchanges) to stay
    # within token limits and keep context relevant
    recent_history = chat_history[-6:]

    # Build the contextualization prompt
    history_text = "\n".join(
        f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
        for msg in recent_history
    )

    contextualize_prompt = (
        "Given the following conversation history and a follow-up question, "
        "rephrase the follow-up question into a standalone question that "
        "can be understood without the conversation history. "
        "Keep it concise and search-friendly.\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"Follow-up Question: {query}\n\n"
        "Standalone Question:"
    )

    try:
        response = llm.invoke(contextualize_prompt)
        standalone = response.content.strip()
        # If the LLM returns something useful, use it; otherwise fall back
        return standalone if standalone else query
    except Exception:
        # If contextualization fails (API error, etc.), use original query
        # — it's better to retrieve with a suboptimal query than to crash
        return query


def retrieve_documents(
    vector_store: FAISS,
    query: str,
    config: Config,
    chat_history: list[dict[str, str]] | None = None,
    llm=None,
) -> list[Document]:
    """
    Main retrieval function: contextualize → search → deduplicate.

    This is called for every user message. It:
    1. Contextualizes the query using conversation history
    2. Searches FAISS for the top-k most similar chunks
    3. Deduplicates results (overlap in chunking can cause near-duplicates)

    Args:
        vector_store: FAISS index containing document embeddings
        query: The user's question
        config: App config (contains top_k setting)
        chat_history: Previous messages for context
        llm: LLM for query contextualization

    Returns:
        List of relevant Document chunks, deduplicated and ordered by relevance
    """
    # Step 1: Contextualize the query for better retrieval
    search_query = contextualize_query(
        query=query,
        chat_history=chat_history or [],
        llm=llm,
    )

    # Step 2: Retrieve top-k chunks from FAISS
    results = vector_store.similarity_search(search_query, k=config.top_k)

    # Step 3: Deduplicate — chunk overlap can cause the same content
    # to appear in multiple retrieved chunks
    deduplicated = _deduplicate_documents(results)

    return deduplicated


def _deduplicate_documents(documents: list[Document]) -> list[Document]:
    """
    Remove near-duplicate documents based on content similarity.

    Two chunks are considered duplicates if they share the same source
    file and page and have significant text overlap. This happens because
    RecursiveCharacterTextSplitter uses overlap between consecutive chunks.

    We use a simple approach: track (source, page, first_100_chars) to
    identify duplicates. This is fast and catches the most common case.
    """
    seen = set()
    unique = []

    for doc in documents:
        # Create a dedup key from source, page, and content prefix
        key = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", 0),
            doc.page_content[:100],  # First 100 chars as fingerprint
        )

        if key not in seen:
            seen.add(key)
            unique.append(doc)

    return unique


def format_retrieved_context(documents: list[Document]) -> str:
    """
    Format retrieved documents into a single context string for the LLM prompt.

    Each chunk is wrapped with its source information so the LLM can
    cite specific documents and pages in its response.

    Args:
        documents: Retrieved document chunks with metadata

    Returns:
        Formatted context string ready to insert into the RAG prompt
    """
    if not documents:
        return "No relevant documents found."

    context_parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        doc_type = doc.metadata.get("type", "unknown")

        context_parts.append(
            f"[Source {i}: {source} | Page: {page} | Type: {doc_type}]\n"
            f"{doc.page_content}\n"
        )

    return "\n---\n".join(context_parts)


def extract_source_citations(documents: list[Document]) -> list[dict]:
    """
    Extract unique source citations from retrieved documents.

    Returns a list of citation dicts that the UI uses to display
    "📄 paper1.pdf — Page 4" below the answer.

    Deduplicates by (source, page) to avoid showing the same citation
    multiple times when multiple chunks come from the same page.

    Args:
        documents: Retrieved document chunks

    Returns:
        List of {"source": filename, "page": page_number, "type": doc_type} dicts
    """
    seen = set()
    citations = []

    for doc in documents:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        doc_type = doc.metadata.get("type", "unknown")

        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append({
                "source": source,
                "page": page,
                "type": doc_type,
            })

    return citations
