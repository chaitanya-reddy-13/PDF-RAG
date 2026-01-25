"""API request and response models."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    """Request model for PDF indexing."""

    pdf_path: str = Field(..., description="Path to the PDF file to index")
    skip_corrupted_pages: bool = Field(
        default=True, description="Skip corrupted pages and continue processing"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "pdf_path": "data/raw_pdfs/document.pdf",
                "skip_corrupted_pages": True,
            }
        }


class IndexResponse(BaseModel):
    """Response model for PDF indexing."""

    success: bool = Field(..., description="Whether indexing was successful")
    pdf_path: str = Field(..., description="Path to the indexed PDF")
    source_pdf_name: str = Field(..., description="Name of the PDF file")
    total_content_items: int = Field(..., description="Total content items extracted")
    total_chunks: int = Field(..., description="Total chunks created")
    text_chunks: int = Field(..., description="Number of text chunks")
    table_chunks: int = Field(..., description="Number of table chunks")
    image_chunks: int = Field(..., description="Number of image chunks")
    errors: List[str] = Field(default_factory=list, description="List of errors if any")


class QueryRequest(BaseModel):
    """Request model for querying the RAG system."""

    query: str = Field(..., description="User query to search for", min_length=1)
    top_k_text: Optional[int] = Field(
        default=5, ge=1, le=50, description="Number of text chunks to retrieve"
    )
    top_k_tables: Optional[int] = Field(
        default=3, ge=1, le=20, description="Number of table chunks to retrieve"
    )
    top_k_images: Optional[int] = Field(
        default=3, ge=1, le=20, description="Number of image chunks to retrieve"
    )
    source_pdf: Optional[str] = Field(
        default=None, description="Filter by source PDF filename"
    )
    page_number: Optional[int] = Field(
        default=None, ge=1, description="Filter by page number"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the main findings?",
                "top_k_text": 5,
                "top_k_tables": 3,
                "top_k_images": 3,
            }
        }


class Citation(BaseModel):
    """Citation model."""

    page: int = Field(..., description="Page number")
    modality: str = Field(..., description="Modality type (text, table, image)")
    source_pdf: str = Field(..., description="Source PDF filename")
    chunk_id: Optional[str] = Field(default=None, description="Chunk identifier")


class QueryResponse(BaseModel):
    """Response model for querying the RAG system."""

    query: str = Field(..., description="Original query")
    summary: str = Field(..., description="Generated summary/answer")
    citations: List[Citation] = Field(..., description="List of citations")
    retrieved_chunks: Dict[str, int] = Field(
        ..., description="Count of retrieved chunks by modality"
    )


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(..., description="Health status")
    version: str = Field(default="1.0.0", description="API version")


class StatsResponse(BaseModel):
    """Response model for system statistics."""

    vector_store_stats: Dict[str, Any] = Field(
        ..., description="Vector store statistics"
    )
    total_indexed_pdfs: int = Field(..., description="Total number of indexed PDFs")



