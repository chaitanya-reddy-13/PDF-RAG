"""API routes for the PDF-RAG system."""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from app.config import settings
from app.db.vector_store import VectorStore
from app.models.api import (
    Citation,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    StatsResponse,
)
from app.rag import (
    Agent,
    HuggingFaceProvider,
    MockLLMProvider,
    OpenAIProvider,
    Retriever,
    index_pdf,
)

router = APIRouter(prefix="/api", tags=["rag"])

# Initialize components (singleton pattern)
_retriever: Optional[Retriever] = None
_agent: Optional[Agent] = None
_vector_store: Optional[VectorStore] = None


def get_retriever() -> Retriever:
    """Get or create Retriever instance."""
    global _retriever
    if _retriever is None:
        vector_store = get_vector_store()
        _retriever = Retriever(
            vector_store=vector_store, default_top_k=settings.default_top_k
        )
    return _retriever


def get_agent() -> Agent:
    """Get or create Agent instance."""
    global _agent
    if _agent is None:
        # Initialize LLM provider based on configuration
        provider_name = settings.llm_provider.lower()

        if provider_name == "huggingface":
            try:
                llm = HuggingFaceProvider(
                    model=settings.llm_model, api_key=settings.hf_api_key
                )
                _agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
                logger.info(f"Initialized Agent with Hugging Face: {settings.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Hugging Face: {e}. Using mock LLM.")
                llm = MockLLMProvider(model=settings.llm_model)
                _agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
        elif provider_name == "openai":
            try:
                llm = OpenAIProvider(
                    model=settings.llm_model, api_key=settings.openai_api_key
                )
                _agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
                logger.info(f"Initialized Agent with OpenAI: {settings.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI: {e}. Using mock LLM.")
                llm = MockLLMProvider(model=settings.llm_model)
                _agent = Agent(
                    llm_provider=llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
        else:  # mock or default
            llm = MockLLMProvider(model=settings.llm_model)
            _agent = Agent(
                llm_provider=llm,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            logger.info(f"Initialized Agent with Mock LLM: {settings.llm_model}")
    return _agent


def get_vector_store() -> VectorStore:
    """Get or create VectorStore instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(
            persist_directory=settings.get_chroma_db_path(),
            collection_name=settings.chroma_collection_name,
            embedding_model=settings.embedding_model,
        )
    return _vector_store


@router.post("/index", response_model=IndexResponse, status_code=status.HTTP_201_CREATED)
async def index_pdf_endpoint(
    request: IndexRequest,
):
    """
    Index a PDF file.

    The PDF will be parsed, chunked, embedded, and stored in the vector database.
    """
    try:
        pdf_path = Path(request.pdf_path)

        if not pdf_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"PDF file not found: {request.pdf_path}",
            )

        if not pdf_path.suffix.lower() == ".pdf":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File is not a PDF: {request.pdf_path}",
            )

        logger.info(f"Indexing PDF: {request.pdf_path}")

        # Index the PDF
        stats = index_pdf(
            pdf_path=str(pdf_path),
            skip_corrupted_pages=request.skip_corrupted_pages,
        )

        return IndexResponse(
            success=stats["success"],
            pdf_path=stats["pdf_path"],
            source_pdf_name=stats["source_pdf_name"],
            total_content_items=stats["total_content_items"],
            total_chunks=stats["total_chunks"],
            text_chunks=stats["text_chunks"],
            table_chunks=stats["table_chunks"],
            image_chunks=stats["image_chunks"],
            errors=stats.get("errors", []),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error indexing PDF: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error indexing PDF: {str(e)}",
        )


@router.post("/index/upload", response_model=IndexResponse, status_code=status.HTTP_201_CREATED)
async def index_pdf_upload(
    file: UploadFile = File(..., description="PDF file to upload and index"),
    skip_corrupted_pages: bool = True,
):
    """
    Upload and index a PDF file.

    The PDF will be saved temporarily, then parsed, chunked, embedded, and stored.
    """
    try:
        # Validate file type
        if not file.filename.endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be a PDF",
            )

        # Save uploaded file
        upload_dir = settings.get_raw_pdfs_path()
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_path = upload_dir / file.filename

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Uploaded PDF: {file.filename}, size: {len(content)} bytes")

        # Index the PDF
        stats = index_pdf(
            pdf_path=str(file_path),
            skip_corrupted_pages=skip_corrupted_pages,
        )

        return IndexResponse(
            success=stats["success"],
            pdf_path=stats["pdf_path"],
            source_pdf_name=stats["source_pdf_name"],
            total_content_items=stats["total_content_items"],
            total_chunks=stats["total_chunks"],
            text_chunks=stats["text_chunks"],
            table_chunks=stats["table_chunks"],
            image_chunks=stats["image_chunks"],
            errors=stats.get("errors", []),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading and indexing PDF: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading and indexing PDF: {str(e)}",
        )


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Query the RAG system.

    Retrieves relevant chunks and generates a response using the LLM agent.
    """
    try:
        retriever = get_retriever()
        agent = get_agent()

        logger.info(f"Processing query: '{request.query[:100]}...'")

        # Retrieve relevant chunks
        retrieved = retriever.retrieve(
            query=request.query,
            top_k_text=request.top_k_text,
            top_k_tables=request.top_k_tables,
            top_k_images=request.top_k_images,
            source_pdf=request.source_pdf,
            page_number=request.page_number,
        )

        # Generate response
        response = agent.generate_response(
            query=request.query, retrieved_context=retrieved
        )

        # Format citations
        citations = [
            Citation(
                page=c["page"],
                modality=c["modality"],
                source_pdf=c.get("source_pdf", "unknown"),
                chunk_id=c.get("chunk_id"),
            )
            for c in response["citations"]
        ]

        return QueryResponse(
            query=request.query,
            summary=response["summary"],
            citations=citations,
            retrieved_chunks={
                "text": len(retrieved.get("text", [])),
                "tables": len(retrieved.get("tables", [])),
                "images": len(retrieved.get("images", [])),
            },
        )

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}",
        )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    Returns the health status of the API.
    """
    try:
        # Check if vector store is accessible
        vector_store = get_vector_store()
        vector_store.collection.count()

        return HealthResponse(status="healthy", version="1.0.0")
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}", exc_info=True)
        return HealthResponse(status="unhealthy", version="1.0.0")


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get system statistics.

    Returns statistics about the vector store and indexed documents.
    """
    try:
        vector_store = get_vector_store()
        stats = vector_store.get_collection_stats()

        # Count unique source PDFs (this is a simplified approach)
        # In a production system, you might want to track this separately
        total_indexed_pdfs = len(
            set(
                [
                    chunk.get("metadata", {}).get("source_pdf")
                    for chunk in vector_store.collection.get(limit=10000)["metadatas"]
                    if chunk.get("source_pdf")
                ]
            )
        )

        return StatsResponse(
            vector_store_stats=stats,
            total_indexed_pdfs=total_indexed_pdfs,
        )

    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting stats: {str(e)}",
        )

