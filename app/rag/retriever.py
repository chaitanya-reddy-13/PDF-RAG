"""Retrieval module for querying the vector database and returning structured results."""

from typing import Dict, List, Optional

from loguru import logger

from app.db.vector_store import VectorStore
from app.models.chunk import Modality


class Retriever:
    """Service for retrieving relevant chunks from the vector database."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        default_top_k: int = 5,
    ):
        """
        Initialize the retriever.

        Args:
            vector_store: Optional VectorStore instance. If None, creates a new one with defaults.
            default_top_k: Default number of results to retrieve per modality.
        """
        if vector_store is None:
            logger.debug("Initializing VectorStore with default settings")
            vector_store = VectorStore()

        self.vector_store = vector_store
        self.default_top_k = default_top_k

        logger.info(
            f"Retriever initialized with default_top_k={default_top_k}, "
            f"collection_size={self.vector_store.collection.count()}"
        )

    def retrieve(
        self,
        query: str,
        top_k_text: Optional[int] = None,
        top_k_tables: Optional[int] = None,
        top_k_images: Optional[int] = None,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
        include_modalities: Optional[List[str]] = None,
    ) -> Dict[str, List[Dict]]:
        """
        Retrieve relevant chunks from the vector database, grouped by modality.

        Args:
            query: User query to search for.
            top_k_text: Number of text chunks to retrieve. If None, uses default_top_k.
            top_k_tables: Number of table chunks to retrieve. If None, uses default_top_k.
            top_k_images: Number of image chunks to retrieve. If None, uses default_top_k.
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.
            include_modalities: Optional list of modalities to include (e.g., ["text", "table"]).
                If None, includes all modalities.

        Returns:
            Dictionary with keys "text", "tables", and "images", each containing a list
            of retrieved chunks. Each chunk is a dictionary with:
                - chunk_id: Chunk identifier
                - content: Chunk content
                - metadata: Chunk metadata (page, source_pdf, etc.)
                - distance: Similarity distance (lower is more similar)
        """
        logger.info(f"Retrieving chunks for query: '{query[:100]}...'")

        # Set default top_k values
        top_k_text = top_k_text if top_k_text is not None else self.default_top_k
        top_k_tables = top_k_tables if top_k_tables is not None else self.default_top_k
        top_k_images = top_k_images if top_k_images is not None else self.default_top_k

        # Determine which modalities to retrieve
        if include_modalities is None:
            include_modalities = ["text", "table", "image"]
        else:
            # Normalize modality names
            include_modalities = [m.lower() for m in include_modalities]

        results: Dict[str, List[Dict]] = {
            "text": [],
            "tables": [],
            "images": [],
        }

        # Retrieve text chunks
        if "text" in include_modalities:
            logger.debug(f"Retrieving {top_k_text} text chunks")
            try:
                text_results = self.vector_store.similarity_search(
                    query=query,
                    top_k=top_k_text,
                    modality=Modality.TEXT,
                    source_pdf=source_pdf,
                    page_number=page_number,
                )
                results["text"] = text_results
                logger.info(f"Retrieved {len(text_results)} text chunks")
            except Exception as e:
                logger.error(f"Error retrieving text chunks: {str(e)}", exc_info=True)
                results["text"] = []

        # Retrieve table chunks
        if "table" in include_modalities or "tables" in include_modalities:
            logger.debug(f"Retrieving {top_k_tables} table chunks")
            try:
                table_results = self.vector_store.similarity_search(
                    query=query,
                    top_k=top_k_tables,
                    modality=Modality.TABLE,
                    source_pdf=source_pdf,
                    page_number=page_number,
                )
                results["tables"] = table_results
                logger.info(f"Retrieved {len(table_results)} table chunks")
            except Exception as e:
                logger.error(f"Error retrieving table chunks: {str(e)}", exc_info=True)
                results["tables"] = []

        # Retrieve image chunks
        if "image" in include_modalities or "images" in include_modalities:
            logger.debug(f"Retrieving {top_k_images} image chunks")
            try:
                image_results = self.vector_store.similarity_search(
                    query=query,
                    top_k=top_k_images,
                    modality=Modality.IMAGE,
                    source_pdf=source_pdf,
                    page_number=page_number,
                )
                results["images"] = image_results
                logger.info(f"Retrieved {len(image_results)} image chunks")
            except Exception as e:
                logger.error(f"Error retrieving image chunks: {str(e)}", exc_info=True)
                results["images"] = []

        # Log summary
        total_results = len(results["text"]) + len(results["tables"]) + len(results["images"])
        logger.info(
            f"Retrieval complete: {total_results} total chunks "
            f"({len(results['text'])} text, {len(results['tables'])} tables, "
            f"{len(results['images'])} images)"
        )

        return results

    def retrieve_all_modalities(
        self,
        query: str,
        top_k: int = 5,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> Dict[str, List[Dict]]:
        """
        Convenience method to retrieve chunks from all modalities with the same top_k.

        Args:
            query: User query to search for.
            top_k: Number of chunks to retrieve per modality.
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.

        Returns:
            Dictionary with keys "text", "tables", and "images".
        """
        return self.retrieve(
            query=query,
            top_k_text=top_k,
            top_k_tables=top_k,
            top_k_images=top_k,
            source_pdf=source_pdf,
            page_number=page_number,
        )

    def retrieve_text_only(
        self,
        query: str,
        top_k: int = 5,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> List[Dict]:
        """
        Convenience method to retrieve only text chunks.

        Args:
            query: User query to search for.
            top_k: Number of text chunks to retrieve.
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.

        Returns:
            List of text chunk dictionaries.
        """
        results = self.retrieve(
            query=query,
            top_k_text=top_k,
            top_k_tables=0,
            top_k_images=0,
            include_modalities=["text"],
            source_pdf=source_pdf,
            page_number=page_number,
        )
        return results["text"]

    def retrieve_tables_only(
        self,
        query: str,
        top_k: int = 5,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> List[Dict]:
        """
        Convenience method to retrieve only table chunks.

        Args:
            query: User query to search for.
            top_k: Number of table chunks to retrieve.
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.

        Returns:
            List of table chunk dictionaries.
        """
        results = self.retrieve(
            query=query,
            top_k_text=0,
            top_k_tables=top_k,
            top_k_images=0,
            include_modalities=["table"],
            source_pdf=source_pdf,
            page_number=page_number,
        )
        return results["tables"]

    def retrieve_images_only(
        self,
        query: str,
        top_k: int = 5,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> List[Dict]:
        """
        Convenience method to retrieve only image chunks.

        Args:
            query: User query to search for.
            top_k: Number of image chunks to retrieve.
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.

        Returns:
            List of image chunk dictionaries.
        """
        results = self.retrieve(
            query=query,
            top_k_text=0,
            top_k_tables=0,
            top_k_images=top_k,
            include_modalities=["image"],
            source_pdf=source_pdf,
            page_number=page_number,
        )
        return results["images"]



