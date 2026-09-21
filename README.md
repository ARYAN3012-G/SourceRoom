# 📚 Multi-PDF RAG Chat

A production-quality **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload multiple PDF and TXT documents and ask natural-language questions about their contents. Answers are grounded exclusively in your uploaded documents — no hallucination.

Built as a portfolio project to demonstrate end-to-end understanding of the RAG pipeline for SDE/AI interviews.

---

## ✨ Features

- **Multi-Document Upload** — Upload and query multiple PDFs and TXT files simultaneously
- **Semantic Search** — FAISS vector index with local HuggingFace embeddings for fast, free similarity search
- **Grounded Answers** — Gemini LLM generates answers using *only* retrieved document context
- **Source Citations** — Every answer shows which document and page the information came from
- **Conversational Memory** — Follow-up questions understand context from previous messages
- **Multi-Hop Retrieval** — Complex questions are decomposed into sub-queries for comprehensive answers
- **Configurable Pipeline** — Adjust chunk size, overlap, and top-k from the UI sidebar
- **Zero API Cost for Embeddings** — Embeddings run locally via sentence-transformers
- **Error Handling** — Graceful handling of corrupted files, missing keys, rate limits, and empty results

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Upload ["📤 Document Ingestion"]
        A[User Uploads PDFs/TXT] --> B[Document Loader<br/>PyMuPDF + Text Reader]
        B --> C[Text Extraction<br/>+ Metadata]
        C --> D[Recursive Text Chunking<br/>chunk_size=800, overlap=150]
        D --> E[Local Embeddings<br/>all-MiniLM-L6-v2]
        E --> F[FAISS Vector Index]
    end

    subgraph Query ["❓ Query Processing"]
        G[User Question] --> H{Has Chat History?}
        H -->|Yes| I[Contextualize Query<br/>Resolve pronouns]
        H -->|No| J[Use Original Query]
        I --> K[Embed Query<br/>Same model]
        J --> K
        K --> L[FAISS Similarity Search<br/>Top-K chunks]
    end

    subgraph Generate ["🤖 Answer Generation"]
        L --> M[Build RAG Prompt<br/>Context + History + Question]
        M --> N[Gemini LLM<br/>gemini-2.0-flash]
        N --> O[Grounded Answer<br/>+ Source Citations]
    end

    F -.-> L
    O --> P[Streamlit Chat UI]
```

---

## 🔄 RAG Pipeline — Step by Step

### 1. Document Loading
PDFs are parsed page-by-page using **PyMuPDF** (`fitz`). Each page becomes a separate document object with metadata (filename, page number, type). TXT files are loaded as a single document.

### 2. Text Chunking
Documents are split into smaller passages using LangChain's **RecursiveCharacterTextSplitter**:
- **chunk_size=800**: Each chunk contains at most 800 characters — enough context for meaningful retrieval without overwhelming the LLM
- **chunk_overlap=150**: Consecutive chunks share 150 characters, preventing information loss at boundaries

### 3. Embedding
Each chunk is converted into a **384-dimensional vector** using `sentence-transformers/all-MiniLM-L6-v2`. This runs **locally on CPU** — no API calls, no cost. Semantically similar texts produce similar vectors.

### 4. FAISS Indexing
Vectors are stored in a **FAISS** (Facebook AI Similarity Search) index using `IndexFlatIP` (exact inner product). Because embeddings are L2-normalized, inner product = cosine similarity.

### 5. Query & Retrieval
The user's question is embedded with the same model. FAISS finds the **top-k** (default: 4) most similar chunks in sub-millisecond time.

### 6. Prompt Construction
Retrieved chunks, conversation history, and the question are assembled into a structured prompt with clear instructions: answer only from context, cite sources, don't hallucinate.

### 7. Answer Generation
**Google Gemini** generates the final answer. The prompt constrains the model to use only the provided evidence.

### 8. Source Citations
The UI displays which documents and pages were used, so the user can verify the answer.

---

## 🛠️ Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Web UI | Streamlit | Rapid prototyping, built-in chat components |
| RAG Orchestration | LangChain | Mature abstractions for documents, splitters, embeddings |
| LLM | Google Gemini (gemini-2.0-flash) | Free tier, fast, good instruction-following |
| Embeddings | HuggingFace sentence-transformers | Local, free, no API quota consumed |
| Embedding Model | all-MiniLM-L6-v2 | 384-dim, fast, strong semantic similarity |
| Vector Store | FAISS | Industry-standard, exact search, no external service |
| PDF Parsing | PyMuPDF (fitz) | Fast, reliable text extraction |
| Text Splitting | RecursiveCharacterTextSplitter | Smart splitting on natural boundaries |
| Config | python-dotenv | Secure API key management |

---

## 📁 Project Structure

```
multi-pdf-rag-chat/
│
├── app.py                  # Streamlit UI — main entry point
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .gitignore              # Keeps .env, __pycache__, etc. out of git
├── .env.example            # Template for environment variables
│
├── src/
│   ├── __init__.py         # Package marker
│   ├── config.py           # Configuration loading & validation
│   ├── document_loader.py  # PDF/TXT loading with metadata
│   ├── embeddings.py       # Local HuggingFace embedding model
│   ├── vector_store.py     # FAISS index: create, save, load, search
│   ├── retriever.py        # Query contextualization & retrieval logic
│   ├── rag_chain.py        # RAG pipeline orchestration
│   └── prompts.py          # Prompt templates for Gemini
│
├── data/
│   └── .gitkeep            # Placeholder for FAISS index storage
│
└── tests/
    └── test_rag.py         # Unit & integration tests
```

### Module Responsibilities

- **`config.py`** → Loads API keys from `.env` / Streamlit Secrets, validates settings
- **`document_loader.py`** → Extracts text from PDFs (per-page) and TXT files, attaches metadata
- **`embeddings.py`** → Initializes the local sentence-transformer model
- **`vector_store.py`** → Creates/saves/loads FAISS indexes, runs similarity search
- **`retriever.py`** → Contextualizes queries using chat history, retrieves and deduplicates chunks
- **`prompts.py`** → Defines the RAG system prompt and prompt assembly logic
- **`rag_chain.py`** → Wires everything together: chunking → embedding → indexing → retrieval → generation
- **`app.py`** → Streamlit UI with sidebar, chat, and source display

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or 3.11
- A Google Gemini API key ([get one free](https://aistudio.google.com/apikey))

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/ARYAN3012-G/multi-pdf-rag-chat.git
cd multi-pdf-rag-chat

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Set up your API key
cp .env.example .env
# Edit .env and add your actual GEMINI_API_KEY
```

---

## 🔑 Gemini API Key Setup

### Local Development
1. Copy `.env.example` to `.env`
2. Replace `your_gemini_api_key_here` with your actual key
3. Never commit `.env` (it's in `.gitignore`)

### Streamlit Community Cloud
1. Go to your app's settings on [share.streamlit.io](https://share.streamlit.io)
2. Navigate to **Secrets**
3. Add:
```toml
GEMINI_API_KEY = "your_actual_key"
GEMINI_MODEL = "gemini-2.0-flash"
```

---

## ▶️ Running Locally

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 💡 Example Questions

After uploading research papers or documents, try:

| Question Type | Example |
|--------------|---------|
| **Factual** | "What dataset was used in the study?" |
| **Specific** | "What is the spatial resolution of Sentinel-2?" |
| **Follow-up** | "What about its temporal resolution?" |
| **Comparison** | "Compare the methods used in Paper A and Paper B." |
| **Multi-hop** | "Which dataset was used in Paper A, and how does its resolution compare with Paper B?" |

---

## 🔍 How FAISS Works in This Project

FAISS (Facebook AI Similarity Search) stores document chunk embeddings as vectors and enables fast nearest-neighbor search.

1. **Indexing**: When you upload documents, each chunk's embedding (384-dim vector) is added to a FAISS `IndexFlatIP` index
2. **Searching**: When you ask a question, your question is embedded into the same 384-dim space
3. **Matching**: FAISS computes the dot product between your question vector and ALL stored vectors
4. **Ranking**: The top-k highest-scoring vectors correspond to the most semantically similar chunks
5. **Returning**: The original text and metadata of those chunks are returned for the RAG prompt

Because our embeddings are L2-normalized, dot product equals cosine similarity. This is exact search — every vector is compared. For our scale (hundreds to thousands of chunks), this takes <1ms.

---

## 🧮 How Embeddings Work

Embeddings convert text into dense numerical vectors that capture semantic meaning.

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Output**: 384-dimensional float vector per text input
- **Property**: Semantically similar texts → similar vectors (high cosine similarity)
- **Local**: Runs on CPU, no API calls, no cost
- **First run**: Downloads ~80MB model weights (cached for subsequent runs)

Example: "machine learning" and "ML algorithms" produce vectors close together, while "chocolate cake" produces a distant vector.

---

## ✂️ How Chunking Works

Documents are split into smaller pieces because:
1. **LLMs have token limits** — can't send entire documents
2. **Precise retrieval** — smaller chunks = less noise in results
3. **Better embeddings** — focused passages produce more meaningful vectors

**RecursiveCharacterTextSplitter** splits on natural boundaries in priority order:
1. `\n\n` (paragraph breaks)
2. `\n` (line breaks)
3. `. ` (sentence endings)
4. ` ` (word boundaries)
5. `` (characters — last resort)

**Overlap** (150 chars): If a key sentence spans the boundary between chunk N and N+1, overlap ensures it appears complete in at least one chunk.

---

## 🎯 How Retrieval Works

1. **Query Contextualization**: If the user asks a follow-up like "What about its accuracy?", the retriever uses conversation history to rephrase it: "What is the accuracy of the ResNet model discussed in paper1.pdf?"
2. **Embedding**: The contextualized query is embedded using the same model as the documents
3. **FAISS Search**: Top-k most similar chunks are retrieved
4. **Deduplication**: Overlapping chunks from the same page are merged
5. **Context Formatting**: Chunks are formatted with source metadata for the prompt

---

## ☁️ Deployment on Streamlit Community Cloud

1. Push your code to GitHub (without `.env`!)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Select your repository, branch (`main`), and main file (`app.py`)
5. Under **Advanced settings → Secrets**, add:
```toml
GEMINI_API_KEY = "your_key"
GEMINI_MODEL = "gemini-2.0-flash"
```
6. Click **Deploy**

> **Note**: The first deployment may take a few minutes to install dependencies and download the embedding model.

---

## ⚠️ Limitations

- **No OCR**: Scanned/image-only PDFs won't have extractable text
- **Token Limits**: Very long documents may exceed Gemini's context window
- **Free Tier**: Gemini free tier has rate limits (~15 requests/minute)
- **No Persistent Storage**: On Streamlit Cloud, uploaded documents are lost on app restart
- **English-Optimized**: The embedding model works best with English text
- **No Authentication**: The app has no user authentication

---

## 🔮 Future Improvements

- [ ] OCR support for scanned PDFs (Tesseract/EasyOCR)
- [ ] Support for DOCX, PPTX, and HTML files
- [ ] Persistent document storage across sessions
- [ ] Streaming LLM responses
- [ ] Hybrid search (semantic + keyword with BM25)
- [ ] Reranking retrieved chunks (e.g., with a cross-encoder)
- [ ] User authentication and multi-user support
- [ ] Export chat history as PDF
- [ ] Advanced visualization of retrieved chunks
- [ ] Fine-tuned embedding models for domain-specific documents

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙋 Author

Built by [ARYAN3012-G](https://github.com/ARYAN3012-G) as a portfolio project for understanding and demonstrating RAG systems.
