"""
vector_store.py — FAISS Vector Index Management
================================================

WHAT IT DOES:
    Creates, saves, loads, and searches a FAISS vector index built from
    document chunk embeddings.

WHY IT'S NEEDED:
    After chunking documents and computing embeddings, we need a way to
    quickly find which chunks are most relevant to a user's question.
    A brute-force comparison of the question against every chunk would
    work for small datasets, but FAISS provides optimized data structures
    that scale to millions of vectors.

HOW FAISS WORKS:
    FAISS (Facebook AI Similarity Search) is a library for efficient
    similarity search of dense vectors.

    In our case:
    1. We use IndexFlatIP (Inner Product) which computes exact dot products
       between the query vector and all stored vectors.
    2. Because our embeddings are L2-normalized (see embeddings.py),
       dot product = cosine similarity. Higher score = more similar.
    3. FAISS returns the top-k highest-scoring vectors, which correspond
       to the most semantically similar document chunks.

    For our use case (hundreds to low thousands of chunks), IndexFlatIP
    gives exact results with sub-millisecond search time. For millions
    of vectors, you'd switch to approximate indexes like IndexIVFFlat.

INPUT:  Document chunks (text + metadata) + embedding model
OUTPUT: A searchable FAISS index that returns the most relevant chunks

CONNECTS TO:
    - embeddings.py (provides the embedding model)
    - retriever.py (queries the index to find relevant chunks)
"""

import os
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import Config


def create_vector_store(
    documents: list[Document],
    embedding_model: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Build a FAISS index from a list of document chunks.

    This is the core indexing step in the RAG pipeline:
    1. Each document's page_content is passed through the embedding model
    2. The resulting vectors are added to the FAISS index
    3. The original text and metadata are stored alongside for retrieval

    Args:
        documents: Chunked documents with text and metadata
        embedding_model: The local HuggingFace embedding model

    Returns:
        A FAISS vector store ready for similarity search

    Raises:
        ValueError: If no documents are provided
    """
    if not documents:
        raise ValueError("Cannot create vector store from empty document list.")

    # FAISS.from_documents handles:
    # 1. Embedding all document texts in batch (efficient)
    # 2. Building the FAISS index
    # 3. Storing the text + metadata for later retrieval
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embedding_model,
    )

    return vector_store


def save_vector_store(
    vector_store: FAISS,
    config: Config,
) -> str:
    """
    Persist the FAISS index to disk so it survives app restarts.

    FAISS serializes to two files:
    - index.faiss: the vector index itself
    - index.pkl: the document texts and metadata (pickled)

    Args:
        vector_store: The FAISS index to save
        config: Config with the save directory path

    Returns:
        The directory path where the index was saved
    """
    save_dir = config.faiss_index_dir
    os.makedirs(save_dir, exist_ok=True)
    vector_store.save_local(save_dir)
    return save_dir


def load_vector_store(
    embedding_model: HuggingFaceEmbeddings,
    config: Config,
) -> FAISS | None:
    """
    Load a previously saved FAISS index from disk.

    Returns None if no saved index exists (first run or after clearing).
    The same embedding model must be used for loading as was used for
    creating — the vector dimensions must match.

    Args:
        embedding_model: Must be the same model used to create the index
        config: Config with the save directory path

    Returns:
        The loaded FAISS index, or None if no saved index exists

    Raises:
        RuntimeError: If the saved index is corrupted or incompatible
    """
    save_dir = config.faiss_index_dir
    index_file = Path(save_dir) / "index.faiss"

    if not index_file.exists():
        return None

    try:
        vector_store = FAISS.load_local(
            save_dir,
            embedding_model,
            allow_dangerous_deserialization=True,
            # allow_dangerous_deserialization is required because FAISS
            # uses pickle. This is safe here because we only load files
            # that we ourselves created.
        )
        return vector_store
    except Exception as e:
        raise RuntimeError(
            f"Failed to load FAISS index from '{save_dir}'. "
            f"Try rebuilding the index. Error: {e}"
        )


def similarity_search(
    vector_store: FAISS,
    query: str,
    k: int = 4,
) -> list[Document]:
    """
    Find the top-k most similar document chunks to the query.

    This is the RETRIEVAL step in RAG:
    1. The query text is embedded using the same model
    2. FAISS computes cosine similarity against all stored vectors
    3. The top-k highest-scoring chunks are returned with their metadata

    The returned Documents contain both the text (for the LLM prompt)
    and metadata (for source citations in the UI).

    Args:
        vector_store: The FAISS index to search
        query: The user's question (will be embedded automatically)
        k: Number of top results to return

    Returns:
        List of the k most relevant Document chunks, ordered by similarity
    """
    results = vector_store.similarity_search(query, k=k)
    return results


def similarity_search_with_scores(
    vector_store: FAISS,
    query: str,
    k: int = 4,
) -> list[tuple[Document, float]]:
    """
    Like similarity_search, but also returns the similarity score.

    Useful for debugging and for filtering out low-quality matches.
    Higher score = more relevant (when using normalized embeddings).

    Args:
        vector_store: The FAISS index to search
        query: The user's question
        k: Number of top results

    Returns:
        List of (Document, score) tuples, ordered by descending similarity
    """
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def delete_vector_store(config: Config) -> None:
    """
    Remove the saved FAISS index files from disk.

    Called when the user wants to clear all documents and start fresh.
    """
    save_dir = Path(config.faiss_index_dir)
    if save_dir.exists():
        for f in save_dir.iterdir():
            f.unlink()
        save_dir.rmdir()
