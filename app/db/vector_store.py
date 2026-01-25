"""Vector store abstraction using ChromaDB for storing and retrieving document chunks."""

import json
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from loguru import logger
from sentence_transformers import SentenceTransformer

from app.models.chunk import Chunk, Modality


class VectorStore:
    """Vector store for storing and retrieving document chunks using ChromaDB."""

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: str = "pdf_chunks",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        """
        Initialize the vector store.

        Args:
            persist_directory: Directory to persist ChromaDB data. If None, uses
                'data/processed/vector_db' relative to project root.
            collection_name: Name of the ChromaDB collection.
            embedding_model: Name of the sentence-transformers model to use.
        """
        if persist_directory is None:
            # Default to data/processed/vector_db
            project_root = Path(__file__).parent.parent.parent
            persist_directory = project_root / "data" / "processed" / "vector_db"

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded. Dimension: {self.embedding_dimension}")

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )

        logger.info(
            f"VectorStore initialized. Collection: {collection_name}, "
            f"Persist directory: {self.persist_directory}, "
            f"Current collection size: {self.collection.count()}"
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Add chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add.
        """
        if not chunks:
            logger.warning("No chunks provided to add_chunks")
            return

        logger.info(f"Adding {len(chunks)} chunks to vector store")

        # Prepare data for ChromaDB
        ids: List[str] = []
        documents: List[str] = []
        embeddings: List[List[float]] = []
        metadatas: List[dict] = []

        for chunk in chunks:
            # Generate embedding text based on modality
            embedding_text = self._get_embedding_text(chunk)

            # Generate embedding
            embedding = self.embedding_model.encode(
                embedding_text, convert_to_numpy=True, normalize_embeddings=True
            ).tolist()

            # Prepare metadata
            metadata = {
                "modality": chunk.modality.value,
                "page_number": chunk.metadata.get("page", 0),
                "source_pdf": chunk.metadata.get("source_pdf", ""),
            }

            # Add image_path if applicable
            if chunk.modality == Modality.IMAGE:
                if isinstance(chunk.content, dict):
                    image_path = chunk.content.get("image_path", "")
                    metadata["image_path"] = image_path
                elif isinstance(chunk.content, str):
                    metadata["image_path"] = chunk.content

            # Store chunk content as JSON string for retrieval
            content_json = json.dumps(chunk.content) if not isinstance(chunk.content, str) else chunk.content

            ids.append(chunk.chunk_id)
            documents.append(content_json)
            embeddings.append(embedding)
            metadatas.append(metadata)

        # Add to ChromaDB collection
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(
                f"Successfully added {len(chunks)} chunks to vector store. "
                f"Total chunks: {self.collection.count()}"
            )
        except Exception as e:
            logger.error(f"Error adding chunks to vector store: {str(e)}", exc_info=True)
            raise

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        modality: Optional[Modality] = None,
        source_pdf: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> List[dict]:
        """
        Search for similar chunks using semantic similarity.

        Args:
            query: Query text to search for.
            top_k: Number of top results to return.
            modality: Optional modality filter (text, table, or image).
            source_pdf: Optional filter by source PDF filename.
            page_number: Optional filter by page number.

        Returns:
            List of dictionaries containing:
                - chunk_id: Chunk identifier
                - content: Chunk content
                - modality: Modality type
                - metadata: Chunk metadata
                - distance: Similarity distance (lower is more similar)
        """
        logger.debug(
            f"Performing similarity search: query='{query[:50]}...', top_k={top_k}, "
            f"modality={modality}, source_pdf={source_pdf}, page_number={page_number}"
        )

        # Generate query embedding
        query_embedding = self.embedding_model.encode(
            query, convert_to_numpy=True, normalize_embeddings=True
        ).tolist()

        # Build where clause for filtering
        where_clause = {}
        if modality:
            where_clause["modality"] = modality.value
        if source_pdf:
            where_clause["source_pdf"] = source_pdf
        if page_number:
            where_clause["page_number"] = page_number

        # Perform search
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause if where_clause else None,
            )

            # Format results
            formatted_results = []
            if results["ids"] and len(results["ids"][0]) > 0:
                for i in range(len(results["ids"][0])):
                    chunk_id = results["ids"][0][i]
                    document = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i] if "distances" in results else None

                    # Parse document content if it's JSON
                    try:
                        content = json.loads(document)
                    except (json.JSONDecodeError, TypeError):
                        content = document

                    formatted_results.append(
                        {
                            "chunk_id": chunk_id,
                            "content": content,
                            "modality": metadata.get("modality"),
                            "metadata": metadata,
                            "distance": distance,
                        }
                    )

            logger.info(
                f"Similarity search completed. Found {len(formatted_results)} results"
            )
            return formatted_results

        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}", exc_info=True)
            raise

    def _get_embedding_text(self, chunk: Chunk) -> str:
        """
        Convert chunk content to text suitable for embedding.

        Args:
            chunk: Chunk object.

        Returns:
            Text representation for embedding.
        """
        if chunk.modality == Modality.TEXT:
            # Text chunks: use content directly
            return str(chunk.content)

        elif chunk.modality == Modality.TABLE:
            # Table chunks: convert to text representation
            if isinstance(chunk.content, list) and len(chunk.content) > 0:
                # Get headers from first row
                headers = list(chunk.content[0].keys()) if isinstance(chunk.content[0], dict) else []
                
                # Create text representation
                table_text = f"Table with columns: {', '.join(headers)}. "
                
                # Add first few rows as context
                row_count = min(3, len(chunk.content))
                for i, row in enumerate(chunk.content[:row_count]):
                    if isinstance(row, dict):
                        row_text = ". ".join([f"{k}: {v}" for k, v in row.items() if v])
                        table_text += f"Row {i+1}: {row_text}. "
                
                if len(chunk.content) > row_count:
                    table_text += f"Total rows: {len(chunk.content)}."
                
                return table_text
            else:
                return "Empty table"

        elif chunk.modality == Modality.IMAGE:
            # Image chunks: use caption if available, otherwise describe the image
            if isinstance(chunk.content, dict):
                caption = chunk.content.get("caption", "")
                image_path = chunk.content.get("image_path", "")
                
                if caption:
                    return f"Image: {caption}"
                elif image_path:
                    # Try to infer description from filename
                    filename = Path(image_path).stem
                    return f"Image from document: {filename}"
                else:
                    return "Image in document"
            elif isinstance(chunk.content, str):
                # If content is just a path string
                filename = Path(chunk.content).stem
                return f"Image from document: {filename}"
            else:
                return "Image in document"

        else:
            # Fallback: convert to string
            return str(chunk.content)

    def delete_collection(self) -> None:
        """
        Delete the entire collection. Use with caution!

        This will remove all stored chunks.
        """
        logger.warning(f"Deleting collection: {self.collection_name}")
        self.client.delete_collection(name=self.collection_name)
        # Recreate empty collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection deleted and recreated")

    def get_collection_stats(self) -> dict:
        """
        Get statistics about the vector store.

        Returns:
            Dictionary with collection statistics.
        """
        count = self.collection.count()
        
        # Get sample to analyze modalities
        sample = self.collection.get(limit=min(1000, count))
        modalities = {}
        if sample["metadatas"]:
            for metadata in sample["metadatas"]:
                mod = metadata.get("modality", "unknown")
                modalities[mod] = modalities.get(mod, 0) + 1

        return {
            "total_chunks": count,
            "collection_name": self.collection_name,
            "embedding_dimension": self.embedding_dimension,
            "modality_distribution": modalities,
        }



