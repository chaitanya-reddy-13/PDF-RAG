"""Data models for PDF content extraction."""

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    """Types of content extracted from PDFs."""

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class PDFContent(BaseModel):
    """Structured representation of extracted PDF content."""

    content_type: ContentType = Field(
        ..., description="Type of content: text, table, or image"
    )
    content: Any = Field(
        ...,
        description="Content data: string for text, list of dicts for tables, file path for images",
    )
    page_number: int = Field(..., ge=1, description="Page number where content was found")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the content (e.g., coordinates, dimensions, confidence)",
    )

    class Config:
        """Pydantic configuration."""

        json_schema_extra = {
            "example": {
                "content_type": "text",
                "content": "This is a sample paragraph extracted from a PDF.",
                "page_number": 1,
                "metadata": {"element_type": "NarrativeText", "confidence": 0.95},
            }
        }



