"""
embeddings.py — Local Embedding Model (Free, No API Calls)
==========================================================

WHAT IT DOES:
    Creates a HuggingFace embedding model that converts text into
    dense numerical vectors (embeddings) entirely on your local machine.

WHY IT'S NEEDED:
    Semantic search requires converting both document chunks and user
    questions into vectors in the same high-dimensional space. Chunks
    with similar meaning end up close together in this space, which is
    how FAISS finds relevant passages.

    We use a LOCAL model instead of an API-based one (like Gemini embeddings)
    to avoid consuming API quota. Embedding thousands of document chunks
    would burn through free-tier limits quickly.

HOW IT WORKS INTERNALLY:
    1. HuggingFaceEmbeddings downloads the model on first use (~80MB)
    2. The model (all-MiniLM-L6-v2) is a small transformer neural network
    3. For each text input, it:
       a. Tokenizes the text into subword tokens
       b. Passes tokens through 6 transformer layers
       c. Pools the output into a single 384-dimensional vector
       d. Normalizes the vector to unit length
    4. The resulting vector captures semantic meaning — similar texts
       produce similar vectors (high cosine similarity)

INPUT:  Text string(s) to embed
OUTPUT: 384-dimensional float vector(s)

CONNECTS TO: vector_store.py (vectors are indexed in FAISS for fast search)
"""

from langchain_huggingface import HuggingFaceEmbeddings

from src.config import Config


def get_embedding_model(config: Config) -> HuggingFaceEmbeddings:
    """
    Initialize and return the local embedding model.

    The model is loaded once and reused for all embedding operations.
    On first run, it downloads the model weights from HuggingFace Hub.
    Subsequent runs use the cached version.

    Model: sentence-transformers/all-MiniLM-L6-v2
    - Dimensions: 384 (compact, fast to search)
    - Speed: ~14,000 sentences/second on CPU
    - Quality: Strong performance on semantic similarity benchmarks
    - Size: ~80MB download, runs on any machine

    Args:
        config: Application config containing the model name

    Returns:
        HuggingFaceEmbeddings instance ready to embed text

    Why HuggingFaceEmbeddings from langchain_huggingface?
        It wraps sentence-transformers and provides a consistent interface
        that works with LangChain's vector store abstractions. FAISS and
        other stores expect an Embeddings object with embed_documents()
        and embed_query() methods.
    """
    return HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        # model_kwargs: passed to the SentenceTransformer constructor
        model_kwargs={"device": "cpu"},  # Use CPU for portability
        # encode_kwargs: passed to model.encode() during embedding
        encode_kwargs={"normalize_embeddings": True},
        # Normalizing ensures cosine similarity = dot product,
        # which FAISS can compute very efficiently with IndexFlatIP.
    )
