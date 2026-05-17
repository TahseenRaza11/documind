"""
RAG Engine — DocuMind
Handles: document ingestion, chunking, embedding, vector storage, retrieval
"""

import os
import time
import hashlib
import PyPDF2
import docx
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import streamlit as st


# ── Constants ──────────────────────────────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # overlap between chunks to preserve context
TOP_K = 4                 # number of chunks to retrieve per query
EMBED_MODEL = "all-MiniLM-L6-v2"   # fast, free, runs locally


# ── Document Loaders ───────────────────────────────────────────────────────────

def load_pdf(file) -> str:
    """Extract raw text from a PDF file object."""
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()


def load_docx(file) -> str:
    """Extract raw text from a .docx file object."""
    doc = docx.Document(file)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])


def load_txt(file) -> str:
    """Read plain text file."""
    return file.read().decode("utf-8", errors="ignore")


def load_document(uploaded_file) -> str:
    """Route uploaded file to the correct loader based on extension."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return load_pdf(uploaded_file)
    elif name.endswith(".docx"):
        return load_docx(uploaded_file)
    elif name.endswith(".txt"):
        return load_txt(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {name}")


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks.
    Overlap preserves context at chunk boundaries — critical for RAG quality.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():          # skip empty chunks
            chunks.append(chunk)
        start += chunk_size - overlap   # slide window with overlap
    return chunks


# ── Vector Store ───────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_embedding_model():
    """Load the embedding model once and cache it for the session."""
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_chroma_client():
    """Create an in-memory ChromaDB client (no server needed)."""
    return chromadb.Client()


def build_collection_id(filename: str) -> str:
    """Generate a stable, unique collection name from the filename."""
    safe = hashlib.md5(filename.encode()).hexdigest()[:12]
    return f"doc_{safe}"


def ingest_document(uploaded_file) -> dict:
    """
    Full ingestion pipeline:
      1. Extract text from file
      2. Chunk into overlapping segments
      3. Embed each chunk using SentenceTransformer
      4. Store embeddings + text in ChromaDB

    Returns metadata dict with stats for the analytics dashboard.
    """
    start_time = time.time()

    # Step 1: Load
    raw_text = load_document(uploaded_file)
    if not raw_text:
        raise ValueError("Could not extract text from document. Is it a scanned PDF?")

    # Step 2: Chunk
    chunks = chunk_text(raw_text)

    # Step 3: Embed
    embed_model = get_embedding_model()
    embeddings = embed_model.encode(chunks, show_progress_bar=False).tolist()

    # Step 4: Store in ChromaDB
    client = get_chroma_client()
    collection_id = build_collection_id(uploaded_file.name)

    # Delete old collection if re-uploading same file
    try:
        client.delete_collection(collection_id)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_id,
        metadata={"hnsw:space": "cosine"}   # cosine similarity for semantic search
    )

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    elapsed = round(time.time() - start_time, 2)

    return {
        "collection_id": collection_id,
        "filename": uploaded_file.name,
        "total_chars": len(raw_text),
        "num_chunks": len(chunks),
        "embed_model": EMBED_MODEL,
        "ingest_time_s": elapsed,
    }


# ── Retrieval ──────────────────────────────────────────────────────────────────

def retrieve_chunks(query: str, collection_id: str, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic retrieval:
      1. Embed the user query
      2. Find top-k most similar chunks in ChromaDB
      3. Return chunks with their similarity scores

    This is the 'R' in RAG — Retrieval.
    """
    embed_model = get_embedding_model()
    query_embedding = embed_model.encode([query]).tolist()

    client = get_chroma_client()
    collection = client.get_collection(collection_id)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "score": round(1 - results["distances"][0][i], 4),  # convert distance to similarity
            "chunk_index": results["ids"][0][i],
        })

    return chunks


# ── Prompt Builder ─────────────────────────────────────────────────────────────

def build_prompt(query: str, chunks: list[dict], system_prompt: str) -> tuple[str, str]:
    """
    Construct the final prompt from retrieved context + user query.
    Returns (system_prompt, user_message) tuple — split for LLM APIs.

    Good prompt engineering = grounding the LLM in retrieved facts only.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks):
        context_blocks.append(f"[Source {i+1} | Similarity: {chunk['score']}]\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_blocks)

    user_message = f"""Use ONLY the context below to answer the question. 
If the answer is not in the context, say "I don't have enough information in the document to answer that."

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    return system_prompt, user_message
