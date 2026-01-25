"""Minimal Streamlit frontend for PDF-RAG system."""

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from loguru import logger

from app.config import settings
from app.rag import (
    Agent,
    HuggingFaceProvider,
    MockLLMProvider,
    OpenAIProvider,
    Retriever,
    index_pdf,
)

# Page configuration
st.set_page_config(
    page_title="PDF-RAG System",
    page_icon="📄",
    layout="wide",
)

# Initialize session state
if "indexed_pdfs" not in st.session_state:
    st.session_state.indexed_pdfs = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "agent" not in st.session_state:
    st.session_state.agent = None


def initialize_components():
    """Initialize retriever and agent components."""
    if st.session_state.retriever is None:
        st.session_state.retriever = Retriever()

    if st.session_state.agent is None:
        # Use configuration to determine LLM provider
        provider_name = settings.llm_provider.lower()
        
        if provider_name == "huggingface":
            try:
                llm = HuggingFaceProvider(
                    model=settings.llm_model, api_key=settings.hf_api_key
                )
                st.session_state.agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
                st.success(f"✅ Using Hugging Face: {settings.llm_model}")
            except Exception as e:
                st.warning(f"Failed to initialize Hugging Face: {e}. Using mock LLM.")
                llm = MockLLMProvider(model=settings.llm_model)
                st.session_state.agent = Agent(llm_provider=llm)
        elif provider_name == "openai":
            try:
                llm = OpenAIProvider(
                    model=settings.llm_model, api_key=settings.openai_api_key
                )
                st.session_state.agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
                st.success(f"✅ Using OpenAI: {settings.llm_model}")
            except Exception as e:
                st.warning(f"Failed to initialize OpenAI: {e}. Using mock LLM.")
                llm = MockLLMProvider(model=settings.llm_model)
                st.session_state.agent = Agent(llm_provider=llm)
        else:  # mock or default
            llm = MockLLMProvider(model=settings.llm_model)
            st.session_state.agent = Agent(
                llm_provider=llm,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            st.info("ℹ️ Using mock LLM for demonstration.")


def main():
    """Main Streamlit application."""
    st.title("📄 PDF-RAG System")
    st.markdown("Upload a PDF, ask questions, and get answers with citations.")

    # Initialize components
    initialize_components()

    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📤 Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a PDF document to index and query",
        )

        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = Path(tmp_file.name)

            # Index PDF
            if st.button("Index PDF", type="primary"):
                with st.spinner("Indexing PDF... This may take a moment."):
                    try:
                        stats = index_pdf(str(tmp_path))
                        if stats["success"]:
                            st.success(
                                f"✅ Indexed successfully!\n"
                                f"- {stats['total_chunks']} chunks created\n"
                                f"- {stats['text_chunks']} text, "
                                f"{stats['table_chunks']} tables, "
                                f"{stats['image_chunks']} images"
                            )
                            st.session_state.indexed_pdfs.append(
                                {
                                    "name": uploaded_file.name,
                                    "path": str(tmp_path),
                                    "stats": stats,
                                }
                            )
                        else:
                            st.warning(
                                f"⚠️ Indexing completed with errors:\n"
                                f"{chr(10).join(stats['errors'])}"
                            )
                    except Exception as e:
                        st.error(f"❌ Error indexing PDF: {str(e)}")
                        logger.error(f"Error indexing PDF: {str(e)}", exc_info=True)

        # Display indexed PDFs
        if st.session_state.indexed_pdfs:
            st.header("📚 Indexed PDFs")
            for pdf_info in st.session_state.indexed_pdfs:
                st.text(f"• {pdf_info['name']}")

    # Main content area
    if not st.session_state.indexed_pdfs:
        st.info("👈 Please upload and index a PDF file to get started.")
        return

    # Query section
    st.header("❓ Ask a Question")
    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the main findings?",
        help="Ask a question about the indexed PDF(s)",
    )

    if query:
        if st.button("Search", type="primary"):
            with st.spinner("Searching and generating response..."):
                try:
                    # Retrieve relevant chunks
                    retrieved = st.session_state.retriever.retrieve(
                        query=query,
                        top_k_text=5,
                        top_k_tables=3,
                        top_k_images=3,
                    )

                    # Generate response
                    response = st.session_state.agent.generate_response(
                        query=query, retrieved_context=retrieved
                    )

                    # Display summary
                    st.header("📝 Summary")
                    st.write(response["summary"])

                    # Display citations
                    if response["citations"]:
                        st.subheader("📚 Citations")
                        citation_text = []
                        for citation in response["citations"]:
                            citation_text.append(
                                f"- Page {citation['page']}, "
                                f"{citation['modality']} "
                                f"({citation.get('source_pdf', 'unknown')})"
                            )
                        st.markdown("\n".join(citation_text))

                    # Display tables
                    table_chunks = retrieved.get("tables", [])
                    if table_chunks:
                        st.header("📊 Relevant Tables")
                        for i, table_chunk in enumerate(table_chunks, 1):
                            with st.expander(
                                f"Table {i} (Page {table_chunk.get('metadata', {}).get('page_number', '?')})"
                            ):
                                content = table_chunk.get("content", [])
                                if isinstance(content, list) and len(content) > 0:
                                    # Convert to DataFrame for better display
                                    try:
                                        df = pd.DataFrame(content)
                                        st.dataframe(df, use_container_width=True)
                                    except Exception:
                                        # Fallback to JSON if DataFrame conversion fails
                                        st.json(content)
                                else:
                                    st.text("Empty table")

                    # Display images
                    image_chunks = retrieved.get("images", [])
                    if image_chunks:
                        st.header("🖼️ Relevant Images")
                        cols = st.columns(min(3, len(image_chunks)))
                        for i, image_chunk in enumerate(image_chunks):
                            col = cols[i % len(cols)]
                            with col:
                                content = image_chunk.get("content", {})
                                if isinstance(content, dict):
                                    image_path = content.get("image_path", "")
                                    caption = content.get("caption", "")
                                else:
                                    image_path = str(content)
                                    caption = ""

                                if image_path and Path(image_path).exists():
                                    st.image(
                                        image_path,
                                        caption=caption or f"Page {image_chunk.get('metadata', {}).get('page_number', '?')}",
                                        use_container_width=True,
                                    )
                                else:
                                    st.text(f"Image not found: {image_path}")

                except Exception as e:
                    st.error(f"❌ Error processing query: {str(e)}")
                    logger.error(f"Error processing query: {str(e)}", exc_info=True)


if __name__ == "__main__":
    main()

