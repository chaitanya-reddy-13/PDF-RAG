"""Configuration management for the PDF-RAG system."""

import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent,
        description="Project root directory",
    )

    # Vector Database
    chroma_db_path: Optional[str] = Field(
        default=None,
        description="Path to ChromaDB persistence directory. If None, uses default.",
    )
    chroma_collection_name: str = Field(
        default="pdf_chunks",
        description="ChromaDB collection name",
    )

    # Embedding Model
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformers model for embeddings",
    )

    # LLM Configuration
    llm_provider: str = Field(
        default="mock",
        description="LLM provider: 'mock', 'huggingface', or 'openai'",
    )
    llm_model: str = Field(
        default="distilgpt2",
        description="LLM model name (varies by provider). "
        "For Hugging Face free tier, recommended: distilgpt2, gpt2, or google/flan-t5-base",
    )
    hf_api_key: Optional[str] = Field(
        default=None,
        description="Hugging Face API key (for free tier)",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key (optional, paid service)",
    )

    # LLM Generation Parameters
    llm_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="LLM temperature for generation",
    )
    llm_max_tokens: Optional[int] = Field(
        default=2000,
        description="Maximum tokens for LLM generation",
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL",
    )
    log_file: Optional[str] = Field(
        default="logs/app.log",
        description="Log file path. If None, logs only to console.",
    )

    # Data Directories
    raw_pdfs_dir: str = Field(
        default="data/raw_pdfs",
        description="Directory for raw PDF files",
    )
    processed_dir: str = Field(
        default="data/processed",
        description="Directory for processed files",
    )
    images_dir: str = Field(
        default="data/processed/images",
        description="Directory for extracted images",
    )

    # Chunking Configuration
    chunk_max_tokens: int = Field(
        default=500,
        ge=1,
        description="Maximum tokens per text chunk",
    )
    chunk_token_overlap: int = Field(
        default=50,
        ge=0,
        description="Token overlap between chunks",
    )

    # Retrieval Configuration
    default_top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Default number of chunks to retrieve",
    )

    class Config:
        """Pydantic configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    def get_chroma_db_path(self) -> Path:
        """Get ChromaDB path, creating default if not set."""
        if self.chroma_db_path:
            return Path(self.chroma_db_path)
        return self.project_root / "data" / "processed" / "vector_db"

    def get_raw_pdfs_path(self) -> Path:
        """Get raw PDFs directory path."""
        path = Path(self.raw_pdfs_dir)
        if not path.is_absolute():
            path = self.project_root / path
        return path

    def get_processed_path(self) -> Path:
        """Get processed files directory path."""
        path = Path(self.processed_dir)
        if not path.is_absolute():
            path = self.project_root / path
        return path

    def get_images_path(self) -> Path:
        """Get images directory path."""
        path = Path(self.images_dir)
        if not path.is_absolute():
            path = self.project_root / path
        return path


# Global settings instance
settings = Settings()



