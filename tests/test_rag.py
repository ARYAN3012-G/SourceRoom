"""
test_rag.py — Tests for the RAG Pipeline Components
====================================================

Tests validate actual behavior of each module:
- Document loading with metadata
- Text chunking with overlap
- Embedding generation
- FAISS indexing and retrieval
- Source citation extraction
- Error handling for edge cases

Run with: python -m pytest tests/test_rag.py -v
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add project root to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from src.config import Config, load_config, validate_config
from src.document_loader import load_pdf, load_txt, load_document, load_multiple_documents
from src.retriever import (
    format_retrieved_context,
    extract_source_citations,
    _deduplicate_documents,
)
from src.prompts import build_rag_prompt, format_chat_history


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_config():
    """Create a test configuration with defaults."""
    return Config(
        gemini_api_key="test_key",
        chunk_size=800,
        chunk_overlap=150,
        top_k=4,
    )


@pytest.fixture
def sample_txt_content():
    """Simple text content for testing."""
    return (
        "Machine learning is a subset of artificial intelligence. "
        "It involves training algorithms on data to make predictions. "
        "Deep learning is a further subset that uses neural networks "
        "with multiple layers. Convolutional neural networks are used "
        "for image classification tasks. Recurrent neural networks are "
        "used for sequential data like text and time series."
    )


@pytest.fixture
def sample_documents():
    """Pre-built documents for testing retrieval and formatting."""
    return [
        Document(
            page_content="Sentinel-2 provides multispectral imagery at 10m resolution.",
            metadata={"source": "paper1.pdf", "page": 4, "type": "pdf"},
        ),
        Document(
            page_content="MODIS captures data at 250m to 1km spatial resolution.",
            metadata={"source": "paper2.pdf", "page": 7, "type": "pdf"},
        ),
        Document(
            page_content="The study area covers the Indo-Gangetic plain.",
            metadata={"source": "paper1.pdf", "page": 5, "type": "pdf"},
        ),
    ]


# =============================================================================
# Config Tests
# =============================================================================

class TestConfig:
    def test_default_config_values(self):
        """Config should have sensible defaults."""
        config = Config()
        assert config.chunk_size == 800
        assert config.chunk_overlap == 150
        assert config.top_k == 4
        assert config.gemini_model == "gemini-2.0-flash"
        assert "MiniLM" in config.embedding_model

    def test_validate_missing_api_key(self):
        """Validation should catch missing API key."""
        config = Config(gemini_api_key="")
        errors = validate_config(config)
        assert any("API key" in e for e in errors)

    def test_validate_valid_config(self):
        """Valid config should produce no errors."""
        config = Config(gemini_api_key="valid_key")
        errors = validate_config(config)
        assert len(errors) == 0

    def test_validate_bad_chunk_size(self):
        """Chunk size below minimum should be caught."""
        config = Config(gemini_api_key="key", chunk_size=50)
        errors = validate_config(config)
        assert any("Chunk size" in e for e in errors)

    def test_validate_overlap_exceeds_chunk(self):
        """Overlap >= chunk_size should be caught."""
        config = Config(gemini_api_key="key", chunk_size=200, chunk_overlap=200)
        errors = validate_config(config)
        assert any("overlap" in e.lower() for e in errors)


# =============================================================================
# Document Loader Tests
# =============================================================================

class TestDocumentLoader:
    def test_load_txt_basic(self, sample_txt_content):
        """TXT loading should produce one Document with correct metadata."""
        content_bytes = sample_txt_content.encode("utf-8")
        docs = load_txt(content_bytes, "test_doc.txt")

        assert len(docs) == 1
        assert docs[0].page_content == sample_txt_content
        assert docs[0].metadata["source"] == "test_doc.txt"
        assert docs[0].metadata["type"] == "txt"
        assert docs[0].metadata["page"] == 1

    def test_load_txt_empty_raises(self):
        """Empty TXT file should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            load_txt(b"   ", "empty.txt")

    def test_load_document_unsupported_type(self):
        """Unsupported file types should raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported"):
            load_document(b"content", "data.csv")

    def test_load_document_routes_txt(self, sample_txt_content):
        """load_document should correctly route .txt files."""
        docs = load_document(sample_txt_content.encode(), "notes.txt")
        assert len(docs) == 1
        assert docs[0].metadata["type"] == "txt"

    def test_load_multiple_with_errors(self, sample_txt_content):
        """Multiple file loading should collect errors without stopping."""
        files = [
            (sample_txt_content.encode(), "good.txt"),
            (b"   ", "empty.txt"),  # This will fail
            (sample_txt_content.encode(), "also_good.txt"),
        ]
        docs, errors = load_multiple_documents(files)

        assert len(docs) == 2  # Two successful loads
        assert len(errors) == 1  # One error
        assert "empty" in errors[0].lower()

    def test_load_pdf_corrupted(self):
        """Corrupted PDF data should raise ValueError."""
        with pytest.raises(ValueError, match="corrupted"):
            load_pdf(b"not a pdf", "bad.pdf")

    def test_metadata_preserved_in_txt(self, sample_txt_content):
        """Metadata fields should all be present and correct."""
        docs = load_txt(sample_txt_content.encode(), "research.txt")
        meta = docs[0].metadata

        assert "source" in meta
        assert "page" in meta
        assert "type" in meta
        assert meta["source"] == "research.txt"


# =============================================================================
# Chunking Tests
# =============================================================================

class TestChunking:
    def test_chunk_documents_produces_chunks(self, sample_config):
        """Chunking should split long documents into multiple chunks."""
        from src.rag_chain import chunk_documents

        # Create a long document (longer than chunk_size)
        long_text = "This is a test sentence about machine learning. " * 100
        docs = [Document(
            page_content=long_text,
            metadata={"source": "test.txt", "page": 1, "type": "txt"},
        )]

        chunks = chunk_documents(docs, sample_config)

        assert len(chunks) > 1  # Should produce multiple chunks
        # Each chunk should be at most chunk_size
        for chunk in chunks:
            assert len(chunk.page_content) <= sample_config.chunk_size + 50
            # +50 tolerance because splitter may slightly exceed limit

    def test_chunk_metadata_preserved(self, sample_config):
        """Chunked documents should retain original metadata."""
        from src.rag_chain import chunk_documents

        long_text = "Important finding about drought detection. " * 100
        docs = [Document(
            page_content=long_text,
            metadata={"source": "paper.pdf", "page": 3, "type": "pdf"},
        )]

        chunks = chunk_documents(docs, sample_config)

        for chunk in chunks:
            assert chunk.metadata["source"] == "paper.pdf"
            assert chunk.metadata["page"] == 3
            assert chunk.metadata["type"] == "pdf"

    def test_chunk_overlap_present(self, sample_config):
        """Consecutive chunks should share overlapping content."""
        from src.rag_chain import chunk_documents

        long_text = "Word " * 500  # Simple repeating pattern
        docs = [Document(
            page_content=long_text,
            metadata={"source": "test.txt", "page": 1, "type": "txt"},
        )]

        chunks = chunk_documents(docs, sample_config)

        if len(chunks) >= 2:
            # The end of chunk 0 should overlap with the start of chunk 1
            # With overlap=150, the last 150 chars of chunk 0 should appear
            # at the start of chunk 1
            tail = chunks[0].page_content[-50:]  # Last 50 chars of chunk 0
            assert tail in chunks[1].page_content  # Should appear in chunk 1

    def test_short_document_not_split(self, sample_config):
        """Documents shorter than chunk_size should not be split."""
        from src.rag_chain import chunk_documents

        short_text = "This is a short document."
        docs = [Document(
            page_content=short_text,
            metadata={"source": "short.txt", "page": 1, "type": "txt"},
        )]

        chunks = chunk_documents(docs, sample_config)
        assert len(chunks) == 1
        assert chunks[0].page_content == short_text


# =============================================================================
# Retriever Tests
# =============================================================================

class TestRetriever:
    def test_format_retrieved_context(self, sample_documents):
        """Context formatting should include source info and text."""
        context = format_retrieved_context(sample_documents)

        assert "paper1.pdf" in context
        assert "Page: 4" in context
        assert "Sentinel-2" in context
        assert "paper2.pdf" in context

    def test_format_empty_context(self):
        """Empty document list should produce informative message."""
        context = format_retrieved_context([])
        assert "No relevant documents" in context

    def test_extract_source_citations(self, sample_documents):
        """Citation extraction should produce unique source/page pairs."""
        citations = extract_source_citations(sample_documents)

        assert len(citations) == 3  # Three unique (source, page) pairs
        sources = [c["source"] for c in citations]
        assert "paper1.pdf" in sources
        assert "paper2.pdf" in sources

    def test_extract_citations_deduplication(self):
        """Duplicate (source, page) pairs should be merged."""
        docs = [
            Document(page_content="A", metadata={"source": "a.pdf", "page": 1, "type": "pdf"}),
            Document(page_content="B", metadata={"source": "a.pdf", "page": 1, "type": "pdf"}),
            Document(page_content="C", metadata={"source": "a.pdf", "page": 2, "type": "pdf"}),
        ]
        citations = extract_source_citations(docs)
        assert len(citations) == 2  # page 1 appears once, page 2 once

    def test_deduplicate_documents(self):
        """Deduplication should remove near-identical chunks."""
        content = "x" * 200
        docs = [
            Document(page_content=content, metadata={"source": "a.pdf", "page": 1}),
            Document(page_content=content, metadata={"source": "a.pdf", "page": 1}),
        ]
        result = _deduplicate_documents(docs)
        assert len(result) == 1


# =============================================================================
# Prompt Tests
# =============================================================================

class TestPrompts:
    def test_build_rag_prompt_contains_all_parts(self):
        """Built prompt should contain context, history, and question."""
        prompt = build_rag_prompt(
            context="Sentinel-2 provides 10m resolution imagery.",
            question="What resolution does Sentinel-2 provide?",
            chat_history="User: Tell me about remote sensing.",
        )

        assert "Sentinel-2" in prompt
        assert "resolution" in prompt
        assert "remote sensing" in prompt
        assert "Grounded Answers Only" in prompt  # System instruction

    def test_build_rag_prompt_no_context(self):
        """Prompt with no context should indicate no documents."""
        prompt = build_rag_prompt(
            context="",
            question="What is machine learning?",
        )
        assert "No documents" in prompt

    def test_format_chat_history_empty(self):
        """Empty history should produce informative message."""
        result = format_chat_history([])
        assert "No previous" in result

    def test_format_chat_history_with_messages(self):
        """Chat history should format roles correctly."""
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        result = format_chat_history(history)
        assert "User: Hello" in result
        assert "Assistant: Hi there!" in result

    def test_format_chat_history_truncation(self):
        """Long history should be truncated to recent messages."""
        history = [
            {"role": "user", "content": f"Message {i}"}
            for i in range(20)
        ]
        result = format_chat_history(history)
        # Should only contain last 8 messages
        assert "Message 19" in result
        assert "Message 0" not in result


# =============================================================================
# Embedding Tests (requires model download, mark as slow)
# =============================================================================

class TestEmbeddings:
    @pytest.mark.slow
    def test_embedding_model_produces_vectors(self):
        """Embedding model should produce 384-dim vectors."""
        from src.embeddings import get_embedding_model

        config = Config()
        model = get_embedding_model(config)

        vector = model.embed_query("test sentence")
        assert len(vector) == 384
        assert isinstance(vector[0], float)

    @pytest.mark.slow
    def test_similar_texts_have_high_similarity(self):
        """Semantically similar texts should produce similar vectors."""
        import numpy as np
        from src.embeddings import get_embedding_model

        config = Config()
        model = get_embedding_model(config)

        v1 = np.array(model.embed_query("machine learning algorithm"))
        v2 = np.array(model.embed_query("ML model training"))
        v3 = np.array(model.embed_query("chocolate cake recipe"))

        # Cosine similarity (vectors are normalized, so dot product = cosine sim)
        sim_related = np.dot(v1, v2)
        sim_unrelated = np.dot(v1, v3)

        assert sim_related > sim_unrelated  # Related texts more similar


# =============================================================================
# FAISS Integration Tests (requires embedding model)
# =============================================================================

class TestFAISS:
    @pytest.mark.slow
    def test_create_and_search_vector_store(self):
        """End-to-end: create index, search it, get relevant results."""
        from src.embeddings import get_embedding_model
        from src.vector_store import create_vector_store, similarity_search

        config = Config()
        model = get_embedding_model(config)

        docs = [
            Document(
                page_content="Sentinel-2 satellite provides 10m resolution multispectral imagery.",
                metadata={"source": "remote_sensing.pdf", "page": 1, "type": "pdf"},
            ),
            Document(
                page_content="Python is a popular programming language for data science.",
                metadata={"source": "python_guide.txt", "page": 1, "type": "txt"},
            ),
            Document(
                page_content="NDVI is calculated from red and near-infrared bands.",
                metadata={"source": "remote_sensing.pdf", "page": 3, "type": "pdf"},
            ),
        ]

        vs = create_vector_store(docs, model)
        results = similarity_search(vs, "What satellite imagery resolution is available?", k=2)

        assert len(results) == 2
        # The remote sensing doc should rank higher than the Python doc
        sources = [r.metadata["source"] for r in results]
        assert "remote_sensing.pdf" in sources

    @pytest.mark.slow
    def test_empty_document_list_raises(self):
        """Creating index from empty list should raise ValueError."""
        from src.embeddings import get_embedding_model
        from src.vector_store import create_vector_store

        config = Config()
        model = get_embedding_model(config)

        with pytest.raises(ValueError, match="empty"):
            create_vector_store([], model)

    @pytest.mark.slow
    def test_metadata_survives_faiss_roundtrip(self):
        """Metadata should be preserved after indexing and retrieval."""
        from src.embeddings import get_embedding_model
        from src.vector_store import create_vector_store, similarity_search

        config = Config()
        model = get_embedding_model(config)

        docs = [
            Document(
                page_content="Drought indices like SPI and SPEI measure water deficit.",
                metadata={"source": "drought_paper.pdf", "page": 12, "type": "pdf"},
            ),
        ]

        vs = create_vector_store(docs, model)
        results = similarity_search(vs, "drought measurement methods", k=1)

        assert results[0].metadata["source"] == "drought_paper.pdf"
        assert results[0].metadata["page"] == 12
        assert results[0].metadata["type"] == "pdf"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
