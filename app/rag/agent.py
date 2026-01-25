"""Agent module for generating responses from retrieved multimodal context."""

import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger

from app.rag.llm_interface import LLMProvider
from app.rag.llm_providers import MockLLMProvider


class Agent:
    """Agent for processing retrieved context and generating structured responses."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 2000,
    ):
        """
        Initialize the agent.

        Args:
            llm_provider: LLM provider instance implementing LLMProvider interface.
            temperature: Sampling temperature for LLM generation.
            max_tokens: Maximum tokens for LLM response.
        """
        self.llm_provider = llm_provider
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(
            f"Agent initialized with LLM: {llm_provider.get_model_name()}, "
            f"temperature={temperature}, max_tokens={max_tokens}"
        )

    def generate_response(
        self,
        query: str,
        retrieved_context: Dict[str, List[Dict]],
    ) -> Dict[str, Any]:
        """
        Generate a response from retrieved multimodal context.

        Args:
            query: User's query.
            retrieved_context: Dictionary with keys "text", "tables", "images",
                each containing a list of retrieved chunks.

        Returns:
            Dictionary with:
                - summary: Generated summary/answer
                - citations: List of citation dictionaries with:
                    - page: Page number
                    - modality: Modality type (text, table, image)
                    - source_pdf: Source PDF filename
                    - chunk_id: Chunk identifier (optional)
        """
        logger.info(f"Generating response for query: '{query[:100]}...'")

        # Construct prompt
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, retrieved_context)

        # Generate response with fallback to mock LLM
        try:
            raw_response = self.llm_provider.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            logger.debug(f"Raw LLM response received: {len(raw_response)} characters")

            # Parse response to extract summary and citations
            parsed_response = self._parse_response(raw_response, retrieved_context)

            logger.info("Response generated successfully")
            return parsed_response

        except Exception as e:
            # If the main provider fails, fallback to mock LLM
            if not isinstance(self.llm_provider, MockLLMProvider):
                logger.warning(
                    f"Primary LLM provider ({self.llm_provider.get_model_name()}) failed: {str(e)}. "
                    f"Falling back to mock LLM for this request."
                )
                try:
                    # Create a temporary mock provider for fallback
                    mock_provider = MockLLMProvider(model="fallback-mock")
                    raw_response = mock_provider.generate(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                    
                    # Parse the mock response
                    parsed_response = self._parse_response(raw_response, retrieved_context)
                    
                    logger.info("Fallback response generated successfully")
                    return parsed_response
                except Exception as fallback_error:
                    logger.error(
                        f"Fallback to mock LLM also failed: {str(fallback_error)}",
                        exc_info=True,
                    )
                    raise RuntimeError(
                        f"Both primary LLM and fallback failed. "
                        f"Primary error: {str(e)}, Fallback error: {str(fallback_error)}"
                    ) from fallback_error
            else:
                # Already using mock, just raise the error
                logger.error(f"Error generating response: {str(e)}", exc_info=True)
                raise

    def _build_system_prompt(self) -> str:
        """Build the system prompt defining the agent's role."""
        return """You are an expert document analyst specializing in extracting and synthesizing information from multimodal documents (text, tables, and images).

Your responsibilities:
1. Analyze retrieved context from PDF documents
2. Synthesize information from text, tables, and images
3. Produce concise, accurate summaries that directly answer the user's query
4. Explicitly reference tables and images when they are relevant to the answer
5. Cite sources with page numbers and modality types (text/table/image)

Guidelines:
- Be concise but comprehensive
- Prioritize the most relevant information
- When tables are referenced, summarize key data points
- When images are referenced, describe what they show
- Always cite your sources with page numbers
- If information is not available in the context, state that clearly
- Maintain accuracy and avoid hallucination"""

    def _build_user_prompt(
        self,
        query: str,
        retrieved_context: Dict[str, List[Dict]],
    ) -> str:
        """Build the user prompt with query and retrieved context."""
        prompt_parts = [f"User Query: {query}\n\n"]

        # Add retrieved text chunks
        text_chunks = retrieved_context.get("text", [])
        if text_chunks:
            prompt_parts.append("=== RETRIEVED TEXT ===\n")
            for i, chunk in enumerate(text_chunks, 1):
                page = chunk.get("metadata", {}).get("page_number", "?")
                source = chunk.get("metadata", {}).get("source_pdf", "unknown")
                content = chunk.get("content", "")
                
                prompt_parts.append(
                    f"\n[Text Chunk {i} - Page {page}, Source: {source}]\n{content}\n"
                )
            prompt_parts.append("\n")

        # Add retrieved table chunks
        table_chunks = retrieved_context.get("tables", [])
        if table_chunks:
            prompt_parts.append("=== RETRIEVED TABLES ===\n")
            for i, chunk in enumerate(table_chunks, 1):
                page = chunk.get("metadata", {}).get("page_number", "?")
                source = chunk.get("metadata", {}).get("source_pdf", "unknown")
                content = chunk.get("content", [])
                
                # Format table as text
                table_text = self._format_table_for_prompt(content)
                
                prompt_parts.append(
                    f"\n[Table {i} - Page {page}, Source: {source}]\n{table_text}\n"
                )
            prompt_parts.append("\n")

        # Add retrieved image chunks
        image_chunks = retrieved_context.get("images", [])
        if image_chunks:
            prompt_parts.append("=== RETRIEVED IMAGES ===\n")
            for i, chunk in enumerate(image_chunks, 1):
                page = chunk.get("metadata", {}).get("page_number", "?")
                source = chunk.get("metadata", {}).get("source_pdf", "unknown")
                content = chunk.get("content", {})
                
                if isinstance(content, dict):
                    image_path = content.get("image_path", "")
                    caption = content.get("caption", "")
                else:
                    image_path = str(content)
                    caption = ""

                prompt_parts.append(
                    f"\n[Image {i} - Page {page}, Source: {source}]\n"
                    f"Image Path: {image_path}\n"
                    f"Caption: {caption if caption else 'No caption available'}\n"
                )
            prompt_parts.append("\n")

        # Add instructions
        prompt_parts.append(
            """=== INSTRUCTIONS ===
Based on the retrieved context above, provide:
1. A concise summary that directly answers the user's query
2. Explicit references to tables/images when relevant
3. Citations in the format: [Page X, modality: text/table/image]

Format your response as:
SUMMARY:
[Your summary here]

CITATIONS:
- Page X, modality: text
- Page Y, modality: table
- Page Z, modality: image
"""
        )

        return "".join(prompt_parts)

    def _format_table_for_prompt(self, table_data: List[Dict]) -> str:
        """Format table data as readable text for the prompt."""
        if not table_data:
            return "Empty table"

        # Get headers from first row
        if isinstance(table_data[0], dict):
            headers = list(table_data[0].keys())
        else:
            return str(table_data)

        # Build table representation
        lines = [f"Columns: {', '.join(headers)}"]
        lines.append(f"Total rows: {len(table_data)}")
        lines.append("\nSample rows:")

        # Show first 3 rows as examples
        for i, row in enumerate(table_data[:3], 1):
            if isinstance(row, dict):
                row_values = [f"{k}: {v}" for k, v in row.items() if v]
                lines.append(f"  Row {i}: {' | '.join(row_values)}")

        if len(table_data) > 3:
            lines.append(f"  ... and {len(table_data) - 3} more rows")

        return "\n".join(lines)

    def _parse_response(
        self,
        raw_response: str,
        retrieved_context: Dict[str, List[Dict]],
    ) -> Dict[str, Any]:
        """
        Parse LLM response to extract summary and citations.

        Args:
            raw_response: Raw text response from LLM.
            retrieved_context: Original retrieved context for validation.

        Returns:
            Dictionary with 'summary' and 'citations' keys.
        """
        # Extract summary section
        summary_match = re.search(
            r"SUMMARY:\s*(.*?)(?=CITATIONS:|$)",
            raw_response,
            re.DOTALL | re.IGNORECASE,
        )
        summary = (
            summary_match.group(1).strip() if summary_match else raw_response.strip()
        )

        # Extract citations section
        citations = []
        citations_match = re.search(
            r"CITATIONS:\s*(.*?)$",
            raw_response,
            re.DOTALL | re.IGNORECASE,
        )

        if citations_match:
            citations_text = citations_match.group(1)
            # Parse citation lines
            citation_lines = re.findall(
                r"Page\s+(\d+)[,\s]+modality:\s*(text|table|image)",
                citations_text,
                re.IGNORECASE,
            )

            for page_str, modality in citation_lines:
                try:
                    page = int(page_str)
                    # Find matching chunks to get source_pdf and chunk_id
                    modality_key = "text" if modality.lower() == "text" else (
                        "tables" if modality.lower() == "table" else "images"
                    )
                    chunks = retrieved_context.get(modality_key, [])

                    # Find chunk from this page
                    matching_chunk = None
                    for chunk in chunks:
                        chunk_page = chunk.get("metadata", {}).get("page_number")
                        if chunk_page == page:
                            matching_chunk = chunk
                            break

                    citation = {
                        "page": page,
                        "modality": modality.lower(),
                        "source_pdf": (
                            matching_chunk.get("metadata", {}).get("source_pdf", "unknown")
                            if matching_chunk
                            else "unknown"
                        ),
                    }

                    if matching_chunk:
                        citation["chunk_id"] = matching_chunk.get("chunk_id")

                    citations.append(citation)

                except ValueError:
                    logger.warning(f"Invalid page number in citation: {page_str}")
                    continue

        # If no structured citations found, try to extract from summary
        if not citations:
            citations = self._extract_citations_from_text(summary, retrieved_context)

        logger.debug(
            f"Parsed response: summary length={len(summary)}, "
            f"citations count={len(citations)}"
        )

        return {
            "summary": summary,
            "citations": citations,
        }

    def _extract_citations_from_text(
        self,
        text: str,
        retrieved_context: Dict[str, List[Dict]],
    ) -> List[Dict]:
        """
        Extract citations from text by matching page numbers mentioned in the response.

        This is a fallback if structured citations are not found.
        """
        citations = []
        all_chunks = (
            retrieved_context.get("text", [])
            + retrieved_context.get("tables", [])
            + retrieved_context.get("images", [])
        )

        # Find all page numbers mentioned in text
        page_numbers = set(re.findall(r"\bpage\s+(\d+)\b", text, re.IGNORECASE))

        for page_str in page_numbers:
            try:
                page = int(page_str)
                # Find chunks from this page
                for chunk in all_chunks:
                    chunk_page = chunk.get("metadata", {}).get("page_number")
                    if chunk_page == page:
                        citation = {
                            "page": page,
                            "modality": chunk.get("modality", "unknown"),
                            "source_pdf": chunk.get("metadata", {}).get(
                                "source_pdf", "unknown"
                            ),
                            "chunk_id": chunk.get("chunk_id"),
                        }
                        if citation not in citations:
                            citations.append(citation)
                        break
            except ValueError:
                continue

        return citations

