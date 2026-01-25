"""Data models for document chunks."""

from enum import Enum
from typing import Any, Dict

from pydantic import BaseModel, Field


class Modality(str, Enum):
    """Modality types for chunks."""

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class Chunk(BaseModel):
    """Represents a chunk of document content for retrieval."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    content: Any = Field(
        ...,
        description="Chunk content: string for text, list of dicts for tables, file path for images",
    )
    modality: Modality = Field(..., description="Modality type: text, table, or image")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata including page number, source PDF, and other relevant information",
    )

    class Config:
        """Pydantic configuration."""

        json_schema_extra = {
            "example": {
                "chunk_id": "chunk_001",
                "content": "This is a sample text chunk.",
                "modality": "text",
                "metadata": {
                    "page": 1,
                    "source_pdf": "document.pdf",
                    "token_count": 8,
                },
            }
        }



