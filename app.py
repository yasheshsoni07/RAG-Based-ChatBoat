"""
app.py
------
Streamlit UI for the PDF RAG chatbot.

Run:
    streamlit run app.py
"""

import os
import traceback
import streamlit as st

from rag_pipeline import RagPipeline, configure_gemini

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

# -------------------------------------------------
# Session State
# -------------------------------------------------

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_indexed" not in st.session_state:
    st.session_state.pdf_indexed = False

if "last_api_key" not in st.session_state:
    st.session_state.last_api_key = ""

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

with st.sidebar:

    st.title("📄 PDF RAG Chatbot")
    st.caption("Ask questions about any PDF using Gemini + FAISS")

    st.subheader("1. Gemini API Key")

    default_key = ""

    api_key = st.text_input(
        "Enter Gemini API Key",
        value=default_key,
        type="password"
    )

    # Always configure Gemini using the key currently in the textbox
    if api_key:
        try:
            configure_gemini(api_key)
            st.session_state.last_api_key = api_key
            st.success("Gemini configured successfully.")
            st.caption(f"Using key: {api_key[:10]}...")
        except Exception as e:
            st.error(f"Gemini configuration failed:\n{e}")

    st.divider()

    st.subheader("2. Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose PDF",
        type=["pdf"]
    )

    with st.expander("⚙️ Advanced Settings"):

        chunk_size = st.slider(
            "Chunk Size",
            200,
            1500,
            800,
            step=50
        )

        chunk_overlap = st.slider(
            "Chunk Overlap",
            0,
            400,
            150,
            step=25
        )

        top_k = st.slider(
            "Retrieved Chunks",
            1,
            10,
            5
        )

        gemini_model = st.selectbox(
    "Gemini Model",
    [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
    ],
    index=0,
)

    if st.button("Process PDF", use_container_width=True):

        if not api_key:
            st.error("Please enter your Gemini API key.")

        elif uploaded_file is None:
            st.error("Please upload a PDF.")

        else:

            with st.spinner("Processing PDF..."):

                try:

                    pipeline = RagPipeline(
                        gemini_model_name=gemini_model,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                    )

                    num_chunks = pipeline.ingest_pdf(uploaded_file)

                    st.session_state.pipeline = pipeline
                    st.session_state.messages = []
                    st.session_state.pdf_indexed = True

                    st.success(
                        f"Successfully indexed {num_chunks} chunks."
                    )

                except Exception as e:
                    st.exception(e)
                    st.code(traceback.format_exc())

    if st.session_state.pdf_indexed:
        st.success(
            f"Document Ready ({st.session_state.pipeline.num_chunks} chunks)"
        )

# -------------------------------------------------
# Main Page
# -------------------------------------------------

st.title("💬 Chat with your PDF")

if not st.session_state.pdf_indexed:

    st.info(
        "Enter your Gemini API key, upload a PDF, and click **Process PDF**."
    )

else:

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.markdown(msg["content"])

            if msg.get("sources"):

                with st.expander("📚 Sources"):

                    for src in msg["sources"]:

                        st.markdown(
                            f"**Page {src.chunk.page}** | Similarity: {src.score:.3f}"
                        )

                        st.caption(src.chunk.text[:500])

    question = st.chat_input(
        "Ask something about the document..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    answer, retrieved = st.session_state.pipeline.ask(question)

                    st.markdown(answer)

                    if retrieved:

                        with st.expander("📚 Sources"):

                            for src in retrieved:

                                st.markdown(
                                    f"**Page {src.chunk.page}** | Similarity: {src.score:.3f}"
                                )

                                st.caption(src.chunk.text[:500])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": retrieved,
                        }
                    )

                except Exception as e:

                    st.exception(e)
                    st.code(traceback.format_exc())