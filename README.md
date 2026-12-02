# PDF RAG Chatbot (Gemini + FAISS + Streamlit)

Upload any PDF, ask questions about it in plain language, and get answers grounded
in the document's actual content — with page-level source citations.

## How it works

1. **PyPDF2** extracts text from every page of the uploaded PDF.
2. The text is split into overlapping chunks (word-based, with configurable
   size/overlap) so context isn't lost at chunk boundaries.
3. **sentence-transformers** (`all-MiniLM-L6-v2` by default) embeds each chunk
   into a vector.
4. **FAISS** builds an in-memory similarity index (cosine similarity via
   normalized inner product) over those vectors.
5. When you ask a question, it's embedded the same way, FAISS retrieves the
   top-k most relevant chunks, and those chunks are stuffed into a prompt sent
   to **Gemini** (`gemini-2.5-flash` by default) to generate the final answer.
6. The Streamlit UI shows the answer plus an expandable "Sources used" panel
   so you can verify what the model based its answer on.

## Project structure

```
pdf-rag-chatbot/
├── app.py            # Streamlit UI
├── rag_pipeline.py   # PDF parsing, chunking, embeddings, FAISS, Gemini calls
├── requirements.txt
└── README.md
```

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a Gemini API key

Grab a free key from [Google AI Studio](https://aistudio.google.com/apikey).

You can either:
- Paste it directly into the sidebar text field when the app runs, **or**
- Set it as an environment variable so it's pre-filled:

```bash
export GEMINI_API_KEY="your-key-here"   # Windows: set GEMINI_API_KEY=your-key-here
```

### 4. Run the app

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

## Using it

1. Enter your Gemini API key in the sidebar (if not already pre-filled).
2. Upload a PDF.
3. Click **Process PDF** — this extracts, chunks, embeds, and indexes the document.
4. Ask questions in the chat box at the bottom of the main panel.
5. Expand **Sources used** under any answer to see which pages/chunks were retrieved.

## Configuration knobs (sidebar → Advanced settings)

| Setting | Default | Effect |
|---|---|---|
| Chunk size (words) | 800 | Larger chunks = more context per chunk, fewer chunks overall |
| Chunk overlap (words) | 150 | Higher overlap reduces the chance of splitting an idea across chunks |
| Chunks retrieved per question | 5 | More chunks = more context sent to Gemini, but higher token cost |
| Gemini model | gemini-2.5-flash | Switch to gemini-2.5-pro for higher-quality (slower/costlier) answers |

## Notes & possible extensions

- Currently the FAISS index is **in-memory per session** — re-uploading or
  restarting clears it. For persistence across sessions, save the FAISS index
  to disk (`faiss.write_index`) and store chunk metadata (e.g. in SQLite/JSON).
- To support multiple PDFs at once, tag each chunk with a `source_file` field
  and either build one index per file or one shared index filtered by source.
- For very large PDFs, consider swapping `IndexFlatIP` for an approximate
  index like `IndexIVFFlat` or `IndexHNSWFlat` for faster search at scale.
- The system prompt instructs Gemini to answer **only** from retrieved
  context and admit when it can't find something — reducing hallucination,
  though it's not foolproof.
