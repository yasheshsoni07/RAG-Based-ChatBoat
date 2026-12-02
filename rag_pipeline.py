"""
rag_pipeline.py
----------------
Core RAG (Retrieval-Augmented Generation) engine for the PDF chatbot.

Responsibilities:
1. Extract text from an uploaded PDF (PyPDF2)
2. Split text into overlapping chunks
3. Embed chunks with sentence-transformers
4. Build/search a FAISS vector index for semantic retrieval
5. Send retrieved context + user question to Gemini API and return the answer
"""

import os
import re
from dataclasses import dataclass, field
from typing import List

import faiss
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    page: int
    chunk_id: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


# --------------------------------------------------------------------------
# PDF text extraction
# --------------------------------------------------------------------------

def extract_text_by_page(pdf_file) -> List[str]:
    """
    Extract text from each page of a PDF.
    `pdf_file` can be a file path (str) or a file-like object (e.g. Streamlit UploadedFile).
    Returns a list of strings, one per page.
    """
    reader = PdfReader(pdf_file)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return pages


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(
    pages: List[str],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Chunk]:
    """
    Split page-level text into overlapping word-based chunks.
    Keeps track of which page each chunk primarily came from.
    """
    chunks: List[Chunk] = []
    chunk_id = 0

    for page_num, raw_text in enumerate(pages, start=1):
        text = clean_text(raw_text)
        if not text:
            continue

        words = text.split(" ")
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_str = " ".join(chunk_words)
            if chunk_str.strip():
                chunks.append(Chunk(text=chunk_str, page=page_num, chunk_id=chunk_id))
                chunk_id += 1

            if end == len(words):
                break
            start = end - chunk_overlap  # overlap for context continuity

    return chunks


# --------------------------------------------------------------------------
# Embedding + FAISS index
# --------------------------------------------------------------------------

class VectorStore:
    """Wraps a sentence-transformers embedder + a FAISS index."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedder = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.chunks: List[Chunk] = []
        self.dim = self.embedder.get_sentence_embedding_dimension()

    def build(self, chunks: List[Chunk]) -> None:
        """Embed all chunks and build a fresh FAISS index (cosine similarity via normalized IP)."""
        self.chunks = chunks
        if not chunks:
            self.index = None
            return

        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
        ).astype("float32")

        index = faiss.IndexFlatIP(self.dim)  # inner product on normalized vectors = cosine similarity
        index.add(embeddings)
        self.index = index

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if self.index is None or not self.chunks:
            return []

        query_vec = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results


# --------------------------------------------------------------------------
# Gemini generation
# --------------------------------------------------------------------------

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided document context. If the answer is not contained in the context, "
    "say you couldn't find that information in the document. Always be concise "
    "and cite the page number(s) you used, like (p. 3)."
)


_client: genai.Client | None = None


def configure_gemini(api_key: str) -> None:
    """Initialize the module-level Gemini client with the given API key."""
    global _client
    _client = genai.Client(api_key=api_key)


def build_prompt(question: str, retrieved: List[RetrievedChunk]) -> str:
    context_blocks = []
    for r in retrieved:
        context_blocks.append(f"[Page {r.chunk.page}]\n{r.chunk.text}")
    context = "\n\n---\n\n".join(context_blocks)

    return (
        f"Context from the document:\n\n{context}\n\n"
        f"---\n\n"
        f"Question: {question}\n\n"
        f"Answer the question using only the context above."
    )


def generate_answer(
    question: str,
    retrieved: List[RetrievedChunk],
    model_name: str = "gemini-3.5-flash",
) -> str:
    """Call the Gemini API with retrieved context and return the generated answer."""
    if _client is None:
        raise RuntimeError("Gemini client not configured. Call configure_gemini(api_key) first.")

    prompt = build_prompt(question, retrieved)
    response = _client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    )
    return response.text


# --------------------------------------------------------------------------
# High-level pipeline object used by the Streamlit app
# --------------------------------------------------------------------------

@dataclass
class RagPipeline:
    embed_model_name: str = "all-MiniLM-L6-v2"
    gemini_model_name: str = "gemini-3.5-flash"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5

    vector_store: VectorStore = field(init=False, default=None)
    num_chunks: int = field(init=False, default=0)

    def __post_init__(self):
        self.vector_store = VectorStore(self.embed_model_name)

    def ingest_pdf(self, pdf_file) -> int:
        """Process a PDF file (path or file-like) and build the vector index. Returns chunk count."""
        pages = extract_text_by_page(pdf_file)
        chunks = chunk_text(pages, self.chunk_size, self.chunk_overlap)
        self.vector_store.build(chunks)
        self.num_chunks = len(chunks)
        return self.num_chunks

    def ask(self, question: str) -> tuple[str, List[RetrievedChunk]]:
        retrieved = self.vector_store.search(question, top_k=self.top_k)
        if not retrieved:
            return "No document has been indexed yet. Please upload a PDF first.", []
        answer = generate_answer(question, retrieved, self.gemini_model_name)
        return answer, retrieved
