"""Indexing pipeline for processing PDFs and storing them in the vector database."""

from pathlib import Path
from typing import Optional

from loguru import logger

from app.db.vector_store import VectorStore
from app.rag.chunker import Chunker
from app.services.pdf_parser import PDFParser


def index_pdf(
    pdf_path: str,
    parser: Optional[PDFParser] = None,
    chunker: Optional[Chunker] = None,
    vector_store: Optional[VectorStore] = None,
    skip_corrupted_pages: bool = True,
) -> dict:
    """
    Complete indexing pipeline: parse PDF, chunk content, generate embeddings, and store.

    Pipeline steps:
    1. Load PDF
    2. Parse text/tables/images
    3. Chunk content
    4. Generate embeddings
    5. Store in ChromaDB

    Args:
        pdf_path: Path to the PDF file to index.
        parser: Optional PDFParser instance. If None, creates a new one with defaults.
        chunker: Optional Chunker instance. If None, creates a new one with defaults.
        vector_store: Optional VectorStore instance. If None, creates a new one with defaults.
        skip_corrupted_pages: If True, skip corrupted pages and continue processing.
            If False, raise exception on corrupted pages.

    Returns:
        Dictionary with indexing statistics:
            - success: bool
            - pdf_path: str
            - total_content_items: int
            - total_chunks: int
            - text_chunks: int
            - table_chunks: int
            - image_chunks: int
            - errors: list of error messages (if any)

    Raises:
        FileNotFoundError: If PDF file does not exist.
        ValueError: If file is not a valid PDF.
    """
    pdf_path = Path(pdf_path)
    source_pdf_name = pdf_path.name

    logger.info(f"=" * 80)
    logger.info(f"Starting indexing pipeline for PDF: {source_pdf_name}")
    logger.info(f"PDF path: {pdf_path}")
    logger.info(f"=" * 80)

    # Initialize components if not provided
    if parser is None:
        logger.debug("Initializing PDFParser with default settings")
        parser = PDFParser()
    if chunker is None:
        logger.debug("Initializing Chunker with default settings")
        chunker = Chunker()
    if vector_store is None:
        logger.debug("Initializing VectorStore with default settings")
        vector_store = VectorStore()

    stats = {
        "success": False,
        "pdf_path": str(pdf_path),
        "source_pdf_name": source_pdf_name,
        "total_content_items": 0,
        "total_chunks": 0,
        "text_chunks": 0,
        "table_chunks": 0,
        "image_chunks": 0,
        "errors": [],
    }

    try:
        # Step 1: Load and Parse PDF
        logger.info("Step 1/5: Loading and parsing PDF...")
        try:
            pdf_contents = parser.parse(pdf_path)
            stats["total_content_items"] = len(pdf_contents)
            logger.info(
                f"✓ Step 1 complete: Extracted {len(pdf_contents)} content items "
                f"({sum(1 for c in pdf_contents if c.content_type.value == 'text')} text, "
                f"{sum(1 for c in pdf_contents if c.content_type.value == 'table')} tables, "
                f"{sum(1 for c in pdf_contents if c.content_type.value == 'image')} images)"
            )
        except Exception as e:
            error_msg = f"Failed to parse PDF: {str(e)}"
            logger.error(error_msg, exc_info=True)
            stats["errors"].append(error_msg)
            if not skip_corrupted_pages:
                raise
            logger.warning("Continuing despite parsing errors...")
            pdf_contents = []

        if not pdf_contents:
            logger.warning("No content extracted from PDF. Skipping remaining steps.")
            return stats

        # Step 2: Chunk Content
        logger.info("Step 2/5: Chunking content...")
        try:
            chunks = chunker.chunk(pdf_contents, source_pdf=source_pdf_name)
            stats["total_chunks"] = len(chunks)
            stats["text_chunks"] = sum(1 for c in chunks if c.modality.value == "text")
            stats["table_chunks"] = sum(1 for c in chunks if c.modality.value == "table")
            stats["image_chunks"] = sum(1 for c in chunks if c.modality.value == "image")
            logger.info(
                f"✓ Step 2 complete: Created {len(chunks)} chunks "
                f"({stats['text_chunks']} text, {stats['table_chunks']} tables, "
                f"{stats['image_chunks']} images)"
            )
        except Exception as e:
            error_msg = f"Failed to chunk content: {str(e)}"
            logger.error(error_msg, exc_info=True)
            stats["errors"].append(error_msg)
            if not skip_corrupted_pages:
                raise
            logger.warning("Continuing despite chunking errors...")
            chunks = []

        if not chunks:
            logger.warning("No chunks created. Skipping embedding and storage steps.")
            return stats

        # Step 3: Generate Embeddings and Store in ChromaDB
        # (Embeddings are generated automatically in vector_store.add_chunks)
        logger.info("Step 3-5/5: Generating embeddings and storing in ChromaDB...")
        try:
            vector_store.add_chunks(chunks)
            logger.info(
                f"✓ Steps 3-5 complete: Successfully indexed {len(chunks)} chunks "
                f"into vector store"
            )
        except Exception as e:
            error_msg = f"Failed to store chunks in vector database: {str(e)}"
            logger.error(error_msg, exc_info=True)
            stats["errors"].append(error_msg)
            if not skip_corrupted_pages:
                raise
            logger.warning("Continuing despite storage errors...")

        # Final statistics
        stats["success"] = len(stats["errors"]) == 0 or skip_corrupted_pages

        logger.info("=" * 80)
        logger.info(f"Indexing pipeline completed for: {source_pdf_name}")
        logger.info(f"Status: {'SUCCESS' if stats['success'] else 'PARTIAL SUCCESS'}")
        logger.info(f"Total content items: {stats['total_content_items']}")
        logger.info(f"Total chunks created: {stats['total_chunks']}")
        logger.info(
            f"Chunks by type: {stats['text_chunks']} text, "
            f"{stats['table_chunks']} tables, {stats['image_chunks']} images"
        )
        if stats["errors"]:
            logger.warning(f"Errors encountered: {len(stats['errors'])}")
            for error in stats["errors"]:
                logger.warning(f"  - {error}")
        logger.info("=" * 80)

        return stats

    except Exception as e:
        error_msg = f"Unexpected error in indexing pipeline: {str(e)}"
        logger.error(error_msg, exc_info=True)
        stats["errors"].append(error_msg)
        stats["success"] = False
        raise



