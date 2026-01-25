"""Chunking module for converting PDF content into retrievable chunks."""

import hashlib
import re
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

import tiktoken
from loguru import logger

from app.models.chunk import Chunk, Modality
from app.models.pdf_content import PDFContent


class Chunker:
    """Service for chunking PDF content into retrievable segments."""

    def __init__(
        self,
        max_tokens: int = 500,
        token_overlap: int = 50,
        encoding_name: str = "cl100k_base",
    ):
        """
        Initialize the chunker.

        Args:
            max_tokens: Maximum number of tokens per text chunk.
            token_overlap: Number of tokens to overlap between consecutive chunks.
            encoding_name: Tokenizer encoding to use (default: cl100k_base for GPT models).
        """
        self.max_tokens = max_tokens
        self.token_overlap = token_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

        logger.info(
            f"Chunker initialized: max_tokens={max_tokens}, "
            f"token_overlap={token_overlap}, encoding={encoding_name}"
        )

    def chunk(self, pdf_contents: List[PDFContent], source_pdf: str) -> List[Chunk]:
        """
        Convert PDF content elements into chunks.

        Args:
            pdf_contents: List of PDFContent objects from PDF parser.
            source_pdf: Name/path of the source PDF file.

        Returns:
            List of Chunk objects ready for retrieval.
        """
        logger.info(
            f"Chunking {len(pdf_contents)} content items from PDF: {source_pdf}"
        )

        chunks: List[Chunk] = []

        for content in pdf_contents:
            if content.content_type.value == "text":
                # Chunk text semantically
                text_chunks = self._chunk_text(
                    text=content.content,
                    page_number=content.page_number,
                    source_pdf=source_pdf,
                    metadata=content.metadata,
                )
                chunks.extend(text_chunks)

            elif content.content_type.value == "table":
                # Keep tables intact
                table_chunk = self._chunk_table(
                    table_data=content.content,
                    page_number=content.page_number,
                    source_pdf=source_pdf,
                    metadata=content.metadata,
                )
                chunks.append(table_chunk)

            elif content.content_type.value == "image":
                # Reference image by file path + caption
                image_chunk = self._chunk_image(
                    image_path=content.content,
                    page_number=content.page_number,
                    source_pdf=source_pdf,
                    metadata=content.metadata,
                )
                chunks.append(image_chunk)

        logger.info(
            f"Created {len(chunks)} chunks from PDF {source_pdf} "
            f"({sum(1 for c in chunks if c.modality == Modality.TEXT)} text, "
            f"{sum(1 for c in chunks if c.modality == Modality.TABLE)} tables, "
            f"{sum(1 for c in chunks if c.modality == Modality.IMAGE)} images)"
        )

        return chunks

    def _chunk_text(
        self,
        text: str,
        page_number: int,
        source_pdf: str,
        metadata: dict,
    ) -> List[Chunk]:
        """
        Chunk text content semantically, respecting token limits.

        Args:
            text: Text content to chunk.
            page_number: Page number where text was found.
            source_pdf: Source PDF filename.
            metadata: Additional metadata from PDF parser.

        Returns:
            List of text chunks.
        """
        if not text or not text.strip():
            return []

        # Split text into sentences for semantic chunking
        sentences = self._split_into_sentences(text)

        if not sentences:
            return []

        chunks: List[Chunk] = []
        current_chunk_sentences: List[str] = []
        current_token_count = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_tokens = len(self.encoding.encode(sentence))

            # If single sentence exceeds max_tokens, split it further
            if sentence_tokens > self.max_tokens:
                # Save current chunk if it has content
                if current_chunk_sentences:
                    chunk = self._create_text_chunk(
                        text=" ".join(current_chunk_sentences),
                        page_number=page_number,
                        source_pdf=source_pdf,
                        metadata=metadata,
                        chunk_index=chunk_index,
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_sentences = []
                    current_token_count = 0

                # Split long sentence into smaller chunks
                long_chunks = self._split_long_sentence(
                    sentence=sentence,
                    page_number=page_number,
                    source_pdf=source_pdf,
                    metadata=metadata,
                    chunk_index=chunk_index,
                )
                chunks.extend(long_chunks)
                chunk_index += len(long_chunks)
                continue

            # Check if adding this sentence would exceed max_tokens
            if current_token_count + sentence_tokens > self.max_tokens:
                # Save current chunk
                if current_chunk_sentences:
                    chunk = self._create_text_chunk(
                        text=" ".join(current_chunk_sentences),
                        page_number=page_number,
                        source_pdf=source_pdf,
                        metadata=metadata,
                        chunk_index=chunk_index,
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                    # Start new chunk with overlap if enabled
                    if self.token_overlap > 0 and len(current_chunk_sentences) > 1:
                        # Keep last few sentences for overlap
                        overlap_sentences = self._get_overlap_sentences(
                            current_chunk_sentences, self.token_overlap
                        )
                        current_chunk_sentences = overlap_sentences
                        current_token_count = sum(
                            len(self.encoding.encode(s)) for s in overlap_sentences
                        )
                    else:
                        current_chunk_sentences = []
                        current_token_count = 0

            # Add sentence to current chunk
            current_chunk_sentences.append(sentence)
            current_token_count += sentence_tokens

        # Add remaining sentences as final chunk
        if current_chunk_sentences:
            chunk = self._create_text_chunk(
                text=" ".join(current_chunk_sentences),
                page_number=page_number,
                source_pdf=source_pdf,
                metadata=metadata,
                chunk_index=chunk_index,
            )
            chunks.append(chunk)

        logger.debug(
            f"Chunked text from page {page_number} into {len(chunks)} chunks"
        )

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using regex.

        Args:
            text: Text to split.

        Returns:
            List of sentences.
        """
        # Pattern to split on sentence boundaries (., !, ? followed by space or end)
        # Preserves abbreviations and decimal numbers
        sentence_pattern = r"(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\s*$"

        sentences = re.split(sentence_pattern, text.strip())
        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    def _split_long_sentence(
        self,
        sentence: str,
        page_number: int,
        source_pdf: str,
        metadata: dict,
        chunk_index: int,
    ) -> List[Chunk]:
        """
        Split a sentence that exceeds max_tokens into smaller chunks.

        Args:
            sentence: Long sentence to split.
            page_number: Page number.
            source_pdf: Source PDF filename.
            metadata: Additional metadata.
            chunk_index: Starting chunk index.

        Returns:
            List of chunks from the long sentence.
        """
        chunks: List[Chunk] = []

        # Split by commas, semicolons, or other punctuation
        parts = re.split(r"[,;:]\s+", sentence)

        current_part = ""
        current_tokens = 0
        idx = chunk_index

        for part in parts:
            part_tokens = len(self.encoding.encode(part))

            if current_tokens + part_tokens > self.max_tokens:
                if current_part:
                    chunk = self._create_text_chunk(
                        text=current_part.rstrip(",;:"),
                        page_number=page_number,
                        source_pdf=source_pdf,
                        metadata=metadata,
                        chunk_index=idx,
                    )
                    chunks.append(chunk)
                    idx += 1

                current_part = part
                current_tokens = part_tokens
            else:
                current_part += ", " + part if current_part else part
                current_tokens += part_tokens

        # Add remaining part
        if current_part:
            chunk = self._create_text_chunk(
                text=current_part,
                page_number=page_number,
                source_pdf=source_pdf,
                metadata=metadata,
                chunk_index=idx,
            )
            chunks.append(chunk)

        return chunks

    def _get_overlap_sentences(
        self, sentences: List[str], target_overlap_tokens: int
    ) -> List[str]:
        """
        Get sentences from the end of a list that approximate target token count.

        Args:
            sentences: List of sentences.
            target_overlap_tokens: Target number of tokens for overlap.

        Returns:
            List of sentences for overlap.
        """
        overlap_sentences: List[str] = []
        overlap_tokens = 0

        # Start from the end and work backwards
        for sentence in reversed(sentences):
            sentence_tokens = len(self.encoding.encode(sentence))
            if overlap_tokens + sentence_tokens <= target_overlap_tokens:
                overlap_sentences.insert(0, sentence)
                overlap_tokens += sentence_tokens
            else:
                break

        return overlap_sentences if overlap_sentences else []

    def _create_text_chunk(
        self,
        text: str,
        page_number: int,
        source_pdf: str,
        metadata: dict,
        chunk_index: int,
    ) -> Chunk:
        """
        Create a text chunk with proper ID and metadata.

        Args:
            text: Text content.
            page_number: Page number.
            source_pdf: Source PDF filename.
            metadata: Additional metadata.
            chunk_index: Chunk index for this page.

        Returns:
            Chunk object.
        """
        # Generate chunk ID based on content hash and index
        content_hash = hashlib.md5(text.encode()).hexdigest()[:8]
        chunk_id = f"{Path(source_pdf).stem}_p{page_number}_t{chunk_index}_{content_hash}"

        token_count = len(self.encoding.encode(text))

        chunk_metadata = {
            "page": page_number,
            "source_pdf": source_pdf,
            "token_count": token_count,
            "chunk_index": chunk_index,
            **metadata,  # Include original metadata
        }

        return Chunk(
            chunk_id=chunk_id,
            content=text,
            modality=Modality.TEXT,
            metadata=chunk_metadata,
        )

    def _chunk_table(
        self,
        table_data: List[dict],
        page_number: int,
        source_pdf: str,
        metadata: dict,
    ) -> Chunk:
        """
        Create a chunk for a table (tables remain intact).

        Args:
            table_data: Table data as list of dictionaries.
            page_number: Page number where table was found.
            source_pdf: Source PDF filename.
            metadata: Additional metadata from PDF parser.

        Returns:
            Chunk object for the table.
        """
        # Generate chunk ID
        table_str = str(table_data)
        content_hash = hashlib.md5(table_str.encode()).hexdigest()[:8]
        table_index = metadata.get("table_index", 0)
        chunk_id = f"{Path(source_pdf).stem}_p{page_number}_table{table_index}_{content_hash}"

        chunk_metadata = {
            "page": page_number,
            "source_pdf": source_pdf,
            "row_count": len(table_data),
            "column_count": len(table_data[0]) if table_data else 0,
            **metadata,  # Include original metadata
        }

        return Chunk(
            chunk_id=chunk_id,
            content=table_data,
            modality=Modality.TABLE,
            metadata=chunk_metadata,
        )

    def _chunk_image(
        self,
        image_path: str,
        page_number: int,
        source_pdf: str,
        metadata: dict,
    ) -> Chunk:
        """
        Create a chunk for an image (referenced by file path + caption if available).

        Args:
            image_path: Path to the extracted image file.
            page_number: Page number where image was found.
            source_pdf: Source PDF filename.
            metadata: Additional metadata from PDF parser (may contain caption).

        Returns:
            Chunk object for the image.
        """
        # Generate chunk ID
        image_name = Path(image_path).stem
        content_hash = hashlib.md5(image_path.encode()).hexdigest()[:8]
        chunk_id = f"{Path(source_pdf).stem}_p{page_number}_img_{content_hash}"

        # Extract caption if available in metadata
        caption = metadata.get("caption") or metadata.get("alt_text") or ""

        # Create content dict with path and caption
        image_content = {
            "image_path": image_path,
            "caption": caption,
        }

        chunk_metadata = {
            "page": page_number,
            "source_pdf": source_pdf,
            "image_filename": Path(image_path).name,
            **{k: v for k, v in metadata.items() if k not in ["caption", "alt_text"]},
        }

        return Chunk(
            chunk_id=chunk_id,
            content=image_content,
            modality=Modality.IMAGE,
            metadata=chunk_metadata,
        )



