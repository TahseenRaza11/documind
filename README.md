# 🧠 DocuMind — Multi-LLM RAG Chatbot

> A production-style Retrieval-Augmented Generation (RAG) chatbot that lets you chat with any document using multiple LLMs — with real-time benchmarking and analytics.

---

## What it does

Upload any PDF, DOCX, or TXT file and ask questions about it. DocuMind:
- **Retrieves** the most semantically relevant passages using vector similarity
- **Augments** a prompt with that context (RAG)
- **Generates** answers via Gemini 2.0 Flash or Groq (Llama 3.3 / Mixtral)
- **Benchmarks** all models side by side on the same query
- **Tracks** latency, token usage, and similarity scores in a live dashboard

---

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Embeddings | SentenceTransformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (in-memory, cosine similarity) |
| LLMs | Google Gemini 2.0 Flash · Groq Llama 3.3 70B · Groq Mixtral 8x7B |
| Analytics | Plotly + Pandas |
| Document parsing | PyPDF2 · python-docx |

---

## Architecture

```
User Query
    │
    ▼
Streamlit UI
    │
    ├── Document Upload
    │       │
    │       ▼
    │   Text Extraction (PDF / DOCX / TXT)
    │       │
    │       ▼
    │   Chunking (500 chars, 100 overlap)
    │       │
    │       ▼
    │   SentenceTransformer Embeddings
    │       │
    │       ▼
    │   ChromaDB Vector Store
    │
    └── Chat Query
            │
            ▼
        Semantic Retrieval (top-k chunks)
            │
            ▼
        Prompt Builder (system + context + query)
            │
            ▼
        LLM Router ──► Gemini 2.0 Flash
                  └──► Groq (Llama / Mixtral)
                            │
                            ▼
                        Answer + Analytics
```

---

## Quickstart

### 1. Clone and install

```bash
git clone <your-repo>
cd documind
pip install -r requirements.txt
```

### 2. Set up API keys

Copy `.env` and add your keys:

```bash
cp .env .env.local
# Edit .env with your keys:
# GEMINI_API_KEY=...  (from https://aistudio.google.com)
# GROQ_API_KEY=...    (from https://console.groq.com)
```

### 3. Run

```bash
streamlit run app.py
```

Open http://localhost:8501

---

## Key features

### RAG pipeline
- Overlapping chunking preserves cross-boundary context
- Cosine similarity retrieval in ChromaDB
- Similarity scores shown per source chunk

### Prompt engineering
- Editable system prompt in the sidebar
- Context-grounded prompt template prevents hallucination
- Low temperature (0.3) for factual RAG responses

### Multi-LLM benchmarking
- Identical query sent to all models simultaneously
- Side-by-side latency, token count, and answer comparison
- Designed to map directly to "benchmarking AI platforms" in the JD

### Analytics dashboard
- Live latency chart per query
- Stacked token usage (prompt vs. completion)
- Per-model averages across the session

---

## Project structure

```
documind/
├── app.py                  # Main Streamlit app
├── requirements.txt
├── .env                    # API keys (never commit this)
└── utils/
    ├── rag_engine.py       # Ingestion, chunking, embedding, retrieval
    ├── llm_router.py       # Gemini + Groq API calls + benchmark mode
    └── analytics.py        # Query logging + Plotly dashboard
```

---

## Interview talking points

1. **Why overlapping chunks?** — Sliding window with overlap preserves semantic context that would be lost at hard boundaries.
2. **Why cosine similarity?** — Direction-based similarity works better than Euclidean distance for high-dimensional embeddings.
3. **Why SentenceTransformers locally?** — Zero latency, no API cost, and `all-MiniLM-L6-v2` is optimized for semantic similarity tasks.
4. **Why low temperature for RAG?** — Reduces hallucination; we want factual retrieval-grounded answers, not creative generation.
5. **What would you add next?** — Multi-document support, hybrid BM25 + dense retrieval, conversation memory, streaming responses.

---

Built by [Your Name] · eTeam AI Internship Project
