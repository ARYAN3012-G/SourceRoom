# 📚 Multi-PDF RAG Chat

A **Retrieval-Augmented Generation (RAG)** chatbot packed into a **single Jupyter notebook**. Upload PDFs and TXT files, ask questions, get grounded answers with **live streaming** and source citations — no hallucination.

---

## ✨ Features

- **Single notebook** — entire pipeline in one file, run top-to-bottom
- **Multi-document upload** — query across multiple PDFs and TXT files at once
- **Live streaming** — answers stream token-by-token as Gemini generates them
- **Source citations** — every answer cites the exact document and page
- **Conversational memory** — follow-up questions resolved using chat history
- **Free embeddings** — local HuggingFace `all-MiniLM-L6-v2`, zero API quota
- **Configurable** — chunk size, overlap, top-k adjustable from the sidebar

---

## 🏗️ RAG Pipeline

```mermaid
flowchart TD
    A[Upload PDFs / TXT] --> B[PyMuPDF + Text Reader]
    B --> C[Per-page Documents + Metadata]
    C --> D[RecursiveCharacterTextSplitter\nchunk=800 overlap=150]
    D --> E[HuggingFace Embeddings\nall-MiniLM-L6-v2  — local, free]
    E --> F[FAISS Vector Index]

    G[User Question] --> H{Chat History?}
    H -->|Yes| I[Contextualize Query\nresolve pronouns via Gemini]
    H -->|No| J[Use as-is]
    I & J --> K[Embed Query]
    K --> L[FAISS Top-K Search]
    F -.-> L
    L --> M[Build RAG Prompt\nContext + History + Question]
    M --> N[Gemini — streaming]
    N --> O[Streamed Answer + Citations]
    O --> P[Streamlit Chat UI]
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Notebook / UI | Jupyter + Streamlit |
| LLM | Google Gemini (`gemini-2.0-flash`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local) |
| Vector Store | FAISS |
| PDF Parsing | PyMuPDF (`fitz`) |
| Text Splitting | LangChain `RecursiveCharacterTextSplitter` |
| RAG Orchestration | LangChain |
| Config | `python-dotenv` |

---

## 📁 Project Structure

```
multi-pdf-rag-chat/
├── multi_pdf_rag_chat.ipynb   ← entire project (run this)
├── .env                        ← your API keys (never committed)
├── .env.example                ← template with placeholder values
├── .gitignore
├── README.md
└── data/
    └── faiss_index/            ← FAISS index saved here at runtime
```

---

## 🚀 Quick Start

### 1. Clone

```bash
git clone https://github.com/ARYAN3012-G/multi-pdf-rag-chat.git
cd multi-pdf-rag-chat
```

### 2. Set your Gemini API key

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash
```

Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

### 3. Open the notebook

```bash
jupyter notebook multi_pdf_rag_chat.ipynb
# or in VS Code: open the file and select your Python kernel
```

### 4. Run All Cells

- **Cell 1** installs all dependencies automatically
- **Final cell** launches Streamlit and opens your browser at `http://localhost:8501`

---

## 📓 Notebook Structure

| Cell | Section | What it does |
|------|---------|--------------|
| 1 | Install | `pip install` all dependencies |
| 2 | Config | Loads `.env`, sets chunk size / top-k / model |
| 3 | Document Loader | PDF (per-page via PyMuPDF) + TXT |
| 4 | Chunker | `RecursiveCharacterTextSplitter` with overlap |
| 5 | Embeddings | Local HuggingFace model (free, ~80 MB download) |
| 6 | FAISS | Build / save / load / search vector index |
| 7 | Prompts | Context formatter, history formatter, citations |
| 8 | Retriever | Query contextualization + deduplication |
| 9 | Gemini LLM | Streaming + non-streaming clients |
| 10 | RAG Pipeline | `ingest()` and `query_rag()` orchestrators |
| 11 | Notebook Test | Inline streaming test (no browser needed) |
| 12–13 | Streamlit App | Full web UI with live streaming, launched from notebook |

---

## 💡 Example Questions

| Type | Example |
|------|---------|
| Factual | *"What dataset was used?"* |
| Specific | *"What is the spatial resolution of Sentinel-2?"* |
| Follow-up | *"What about its temporal resolution?"* |
| Comparison | *"Compare the methods in Paper A and Paper B."* |
| Multi-hop | *"Which dataset does Paper A use, and how does its resolution compare to Paper B's?"* |

---

## 🔑 How Each Component Works

**Chunking** — Documents are split into 800-character passages with 150-character overlap. Overlap prevents losing information at chunk boundaries — if a key sentence straddles two chunks, it appears complete in at least one.

**Embeddings** — `all-MiniLM-L6-v2` converts text to 384-dimensional vectors locally. Similar meanings → similar vectors → correct retrieval.

**FAISS** — Stores all chunk vectors and finds the top-k nearest matches to your question using exact inner-product search (≡ cosine similarity for normalized vectors).

**Query Contextualization** — Follow-up questions like *"What about its accuracy?"* are rephrased by Gemini into standalone queries before retrieval, so FAISS can find the right chunks.

**Streaming** — `ChatGoogleGenerativeAI(streaming=True)` returns an iterator of chunks. The UI appends each token to a placeholder, giving a live typing effect with a blinking cursor `▌`.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push your repo to GitHub (`.env` is gitignored — never committed)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Point to `app_nb.py` *(generated by the notebook's Cell 12)*
4. Add secrets:

```toml
GEMINI_API_KEY = "your_key"
GEMINI_MODEL   = "gemini-2.0-flash"
```

---

## ⚠️ Limitations

- Scanned / image-only PDFs need OCR first
- Gemini free tier: ~15 requests/minute
- No persistent storage on Streamlit Cloud (index rebuilds on restart)
- Optimized for English text

---

## 🔮 Future Improvements

- [ ] Streaming direct in the notebook output (ipywidgets)
- [ ] OCR support for scanned PDFs
- [ ] Hybrid BM25 + semantic search
- [ ] Cross-encoder reranking
- [ ] Export chat history

---

## 📄 License

MIT — open source, free to use and modify.
