"""Evaluation script for RAG system.

Checks:
- Retrieval precision (are chunks relevant?)
- Modality coverage (text + tables + images)
- Hallucination detection (LLM should not invent)

TODO:
- Integrate RAGAS framework for comprehensive evaluation
- Add manual evaluation hooks for human-in-the-loop assessment
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

# Add parent directory to path for imports
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.rag import Agent, MockLLMProvider, OpenAIProvider, Retriever


class RAGEvaluator:
    """Evaluator for RAG system performance."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        agent: Optional[Agent] = None,
    ):
        """
        Initialize the evaluator.

        Args:
            retriever: Optional Retriever instance. If None, creates a new one.
            agent: Optional Agent instance. If None, creates one with MockLLMProvider.
        """
        if retriever is None:
            self.retriever = Retriever()
        else:
            self.retriever = retriever

        if agent is None:
            # Use mock LLM for evaluation if no agent provided
            llm = MockLLMProvider()
            self.agent = Agent(llm_provider=llm)
        else:
            self.agent = agent

        logger.info("RAGEvaluator initialized")

    def evaluate_retrieval_precision(
        self,
        query: str,
        retrieved_chunks: Dict[str, List[Dict]],
        ground_truth_keywords: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Evaluate retrieval precision by checking if retrieved chunks are relevant.

        Args:
            query: The search query.
            retrieved_chunks: Retrieved chunks from the retriever.
            ground_truth_keywords: Optional list of keywords that should appear in relevant chunks.

        Returns:
            Dictionary with precision metrics:
                - text_precision: Precision for text chunks (0.0 to 1.0)
                - table_precision: Precision for table chunks
                - image_precision: Precision for image chunks
                - overall_precision: Overall precision across all modalities
        """
        logger.info(f"Evaluating retrieval precision for query: '{query[:50]}...'")

        query_lower = query.lower()
        query_keywords = set(re.findall(r"\b\w+\b", query_lower))

        if ground_truth_keywords:
            expected_keywords = set(kw.lower() for kw in ground_truth_keywords)
        else:
            expected_keywords = query_keywords

        results = {
            "text_precision": 0.0,
            "table_precision": 0.0,
            "image_precision": 0.0,
            "overall_precision": 0.0,
        }

        total_relevant = 0
        total_chunks = 0

        # Evaluate text chunks
        text_chunks = retrieved_chunks.get("text", [])
        if text_chunks:
            text_relevant = 0
            for chunk in text_chunks:
                content = str(chunk.get("content", "")).lower()
                chunk_keywords = set(re.findall(r"\b\w+\b", content))
                # Check if chunk contains query keywords or expected keywords
                overlap = len(chunk_keywords & expected_keywords)
                if overlap > 0 or any(kw in content for kw in query_keywords):
                    text_relevant += 1
            results["text_precision"] = (
                text_relevant / len(text_chunks) if text_chunks else 0.0
            )
            total_relevant += text_relevant
            total_chunks += len(text_chunks)

        # Evaluate table chunks
        table_chunks = retrieved_chunks.get("tables", [])
        if table_chunks:
            table_relevant = 0
            for chunk in table_chunks:
                content = str(chunk.get("content", "")).lower()
                chunk_keywords = set(re.findall(r"\b\w+\b", content))
                overlap = len(chunk_keywords & expected_keywords)
                if overlap > 0 or any(kw in content for kw in query_keywords):
                    table_relevant += 1
            results["table_precision"] = (
                table_relevant / len(table_chunks) if table_chunks else 0.0
            )
            total_relevant += table_relevant
            total_chunks += len(table_chunks)

        # Evaluate image chunks
        image_chunks = retrieved_chunks.get("images", [])
        if image_chunks:
            image_relevant = 0
            for chunk in image_chunks:
                content = chunk.get("content", {})
                if isinstance(content, dict):
                    caption = str(content.get("caption", "")).lower()
                    image_path = str(content.get("image_path", "")).lower()
                    combined = caption + " " + image_path
                else:
                    combined = str(content).lower()

                chunk_keywords = set(re.findall(r"\b\w+\b", combined))
                overlap = len(chunk_keywords & expected_keywords)
                if overlap > 0 or any(kw in combined for kw in query_keywords):
                    image_relevant += 1
            results["image_precision"] = (
                image_relevant / len(image_chunks) if image_chunks else 0.0
            )
            total_relevant += image_relevant
            total_chunks += len(image_chunks)

        # Overall precision
        results["overall_precision"] = (
            total_relevant / total_chunks if total_chunks > 0 else 0.0
        )

        logger.info(
            f"Retrieval precision: text={results['text_precision']:.2f}, "
            f"table={results['table_precision']:.2f}, "
            f"image={results['image_precision']:.2f}, "
            f"overall={results['overall_precision']:.2f}"
        )

        return results

    def evaluate_modality_coverage(
        self,
        retrieved_chunks: Dict[str, List[Dict]],
    ) -> Dict[str, any]:
        """
        Evaluate modality coverage - check if all relevant modalities are retrieved.

        Args:
            retrieved_chunks: Retrieved chunks from the retriever.

        Returns:
            Dictionary with coverage metrics:
                - has_text: Boolean indicating if text chunks were retrieved
                - has_tables: Boolean indicating if table chunks were retrieved
                - has_images: Boolean indicating if image chunks were retrieved
                - text_count: Number of text chunks
                - table_count: Number of table chunks
                - image_count: Number of image chunks
                - coverage_score: Score from 0.0 to 1.0 based on modality diversity
        """
        logger.info("Evaluating modality coverage")

        text_chunks = retrieved_chunks.get("text", [])
        table_chunks = retrieved_chunks.get("tables", [])
        image_chunks = retrieved_chunks.get("images", [])

        has_text = len(text_chunks) > 0
        has_tables = len(table_chunks) > 0
        has_images = len(image_chunks) > 0

        # Coverage score: higher if multiple modalities are present
        modalities_present = sum([has_text, has_tables, has_images])
        coverage_score = modalities_present / 3.0

        results = {
            "has_text": has_text,
            "has_tables": has_tables,
            "has_images": has_images,
            "text_count": len(text_chunks),
            "table_count": len(table_chunks),
            "image_count": len(image_chunks),
            "coverage_score": coverage_score,
        }

        logger.info(
            f"Modality coverage: text={has_text} ({len(text_chunks)}), "
            f"tables={has_tables} ({len(table_chunks)}), "
            f"images={has_images} ({len(image_chunks)}), "
            f"score={coverage_score:.2f}"
        )

        return results

    def evaluate_hallucination(
        self,
        query: str,
        retrieved_chunks: Dict[str, List[Dict]],
        generated_summary: str,
    ) -> Dict[str, any]:
        """
        Evaluate hallucination by checking if the summary contains information not in retrieved context.

        Args:
            query: The original query.
            retrieved_chunks: Retrieved chunks used for generation.
            generated_summary: The summary generated by the agent.

        Returns:
            Dictionary with hallucination metrics:
                - hallucination_score: Score from 0.0 to 1.0 (lower is better, 0 = no hallucination)
                - unverifiable_claims: List of potentially unverifiable claims
                - citation_coverage: Ratio of claims that can be traced to citations
        """
        logger.info("Evaluating hallucination detection")

        # Extract all content from retrieved chunks
        all_retrieved_content = []
        for modality in ["text", "tables", "images"]:
            chunks = retrieved_chunks.get(modality, [])
            for chunk in chunks:
                content = chunk.get("content", "")
                if isinstance(content, (dict, list)):
                    content = json.dumps(content)
                all_retrieved_content.append(str(content).lower())

        combined_context = " ".join(all_retrieved_content)

        # Extract sentences from generated summary
        summary_sentences = re.split(r"[.!?]\s+", generated_summary)
        summary_sentences = [s.strip() for s in summary_sentences if s.strip()]

        unverifiable_claims = []
        verifiable_count = 0

        for sentence in summary_sentences:
            sentence_lower = sentence.lower()
            # Skip very short sentences or citations
            if len(sentence) < 10 or "page" in sentence_lower or "citation" in sentence_lower:
                continue

            # Check if sentence contains information that can be verified in context
            sentence_keywords = set(re.findall(r"\b\w{4,}\b", sentence_lower))
            if sentence_keywords:
                # Check if at least some keywords appear in retrieved context
                context_keywords = set(re.findall(r"\b\w{4,}\b", combined_context))
                overlap = len(sentence_keywords & context_keywords)

                # If less than 30% of keywords overlap, might be hallucination
                if overlap / len(sentence_keywords) < 0.3:
                    unverifiable_claims.append(sentence)
                else:
                    verifiable_count += 1

        total_claims = len(summary_sentences)
        hallucination_score = (
            len(unverifiable_claims) / total_claims if total_claims > 0 else 0.0
        )
        citation_coverage = (
            verifiable_count / total_claims if total_claims > 0 else 0.0
        )

        results = {
            "hallucination_score": hallucination_score,
            "unverifiable_claims": unverifiable_claims,
            "citation_coverage": citation_coverage,
            "total_claims": total_claims,
            "verifiable_claims": verifiable_count,
        }

        logger.info(
            f"Hallucination evaluation: score={hallucination_score:.2f} "
            f"(lower is better), unverifiable={len(unverifiable_claims)}, "
            f"citation_coverage={citation_coverage:.2f}"
        )

        return results

    def evaluate_query(
        self,
        query: str,
        ground_truth_keywords: Optional[List[str]] = None,
    ) -> Dict[str, any]:
        """
        Run complete evaluation for a single query.

        Args:
            query: The query to evaluate.
            ground_truth_keywords: Optional keywords that should appear in relevant chunks.

        Returns:
            Dictionary with all evaluation metrics.
        """
        logger.info(f"Running complete evaluation for query: '{query[:50]}...'")

        # Retrieve chunks
        retrieved = self.retriever.retrieve(
            query=query,
            top_k_text=5,
            top_k_tables=3,
            top_k_images=3,
        )

        # Generate response
        response = self.agent.generate_response(query=query, retrieved_context=retrieved)

        # Run evaluations
        precision_metrics = self.evaluate_retrieval_precision(
            query=query,
            retrieved_chunks=retrieved,
            ground_truth_keywords=ground_truth_keywords,
        )

        coverage_metrics = self.evaluate_modality_coverage(retrieved_chunks=retrieved)

        hallucination_metrics = self.evaluate_hallucination(
            query=query,
            retrieved_chunks=retrieved,
            generated_summary=response["summary"],
        )

        return {
            "query": query,
            "retrieval_precision": precision_metrics,
            "modality_coverage": coverage_metrics,
            "hallucination_detection": hallucination_metrics,
            "response": response,
            "retrieved_chunks_count": {
                "text": len(retrieved.get("text", [])),
                "tables": len(retrieved.get("tables", [])),
                "images": len(retrieved.get("images", [])),
            },
        }

    def evaluate_batch(
        self,
        queries: List[str],
        ground_truth_keywords: Optional[List[List[str]]] = None,
    ) -> Dict[str, any]:
        """
        Evaluate multiple queries and compute aggregate metrics.

        Args:
            queries: List of queries to evaluate.
            ground_truth_keywords: Optional list of keyword lists (one per query).

        Returns:
            Dictionary with aggregate metrics and per-query results.
        """
        logger.info(f"Running batch evaluation for {len(queries)} queries")

        results = []
        for i, query in enumerate(queries):
            keywords = (
                ground_truth_keywords[i] if ground_truth_keywords else None
            )
            result = self.evaluate_query(query, ground_truth_keywords=keywords)
            results.append(result)

        # Compute aggregate metrics
        avg_precision = sum(
            r["retrieval_precision"]["overall_precision"] for r in results
        ) / len(results) if results else 0.0

        avg_coverage = sum(
            r["modality_coverage"]["coverage_score"] for r in results
        ) / len(results) if results else 0.0

        avg_hallucination = sum(
            r["hallucination_detection"]["hallucination_score"] for r in results
        ) / len(results) if results else 0.0

        return {
            "aggregate_metrics": {
                "average_retrieval_precision": avg_precision,
                "average_modality_coverage": avg_coverage,
                "average_hallucination_score": avg_hallucination,
            },
            "per_query_results": results,
            "total_queries": len(queries),
        }


def main():
    """Main evaluation script."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RAG system")
    parser.add_argument(
        "--query",
        type=str,
        help="Single query to evaluate",
    )
    parser.add_argument(
        "--queries-file",
        type=str,
        help="JSON file with list of queries to evaluate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Output file for evaluation results",
    )
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use OpenAI instead of mock LLM (requires OPENAI_API_KEY)",
    )

    args = parser.parse_args()

    # Initialize evaluator
    agent = None
    if args.use_openai:
        import os

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            llm = OpenAIProvider(model="gpt-3.5-turbo", api_key=api_key)
            agent = Agent(llm_provider=llm)
        else:
            logger.warning("OPENAI_API_KEY not found. Using mock LLM.")
            llm = MockLLMProvider()
            agent = Agent(llm_provider=llm)
    else:
        llm = MockLLMProvider()
        agent = Agent(llm_provider=llm)

    evaluator = RAGEvaluator(agent=agent)

    # Run evaluation
    if args.query:
        # Single query evaluation
        result = evaluator.evaluate_query(args.query)
        results = {"single_query": result}
    elif args.queries_file:
        # Batch evaluation from file
        with open(args.queries_file, "r") as f:
            queries_data = json.load(f)
            queries = queries_data.get("queries", [])
            keywords = queries_data.get("ground_truth_keywords", None)
        results = evaluator.evaluate_batch(queries, ground_truth_keywords=keywords)
    else:
        # Default: run with sample queries
        logger.info("No query provided. Running with sample queries.")
        sample_queries = [
            "What is the main topic?",
            "What data is shown in the tables?",
            "What images or charts are included?",
        ]
        results = evaluator.evaluate_batch(sample_queries)

    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Evaluation results saved to: {output_path}")

    # Print summary
    if "aggregate_metrics" in results:
        metrics = results["aggregate_metrics"]
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Average Retrieval Precision: {metrics['average_retrieval_precision']:.2%}")
        print(f"Average Modality Coverage: {metrics['average_modality_coverage']:.2%}")
        print(f"Average Hallucination Score: {metrics['average_hallucination_score']:.2%} (lower is better)")
        print("=" * 60)


# TODO: Integrate RAGAS framework
# RAGAS (Retrieval Augmented Generation Assessment) provides:
# - Context precision
# - Context recall
# - Faithfulness
# - Answer relevancy
# - Answer semantic similarity
# See: https://github.com/explodinggradients/ragas

# TODO: Add manual evaluation hooks
# - Create interface for human evaluators to rate:
#   - Relevance of retrieved chunks (1-5 scale)
#   - Quality of generated summary (1-5 scale)
#   - Presence of hallucinations (yes/no)
#   - Completeness of answer (1-5 scale)
# - Store manual evaluations alongside automated metrics
# - Support for A/B testing different configurations

if __name__ == "__main__":
    main()



