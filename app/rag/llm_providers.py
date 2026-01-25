"""Concrete LLM provider implementations."""

import os
from typing import Optional

from loguru import logger

from app.rag.llm_interface import LLMProvider


class HuggingFaceProvider(LLMProvider):
    """Hugging Face Inference API implementation (free tier available)."""

    def __init__(
        self,
        model: str = "distilgpt2",
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
    ):
        """
        Initialize Hugging Face provider.

        Args:
            model: Hugging Face model name (e.g., 'google/flan-t5-large').
            api_key: Hugging Face API token. If None, reads from HF_API_KEY environment variable.
            api_url: Custom API URL. If None, uses Hugging Face Inference API.
        """
        # Try to use huggingface_hub InferenceClient (recommended)
        try:
            from huggingface_hub import InferenceClient
            self.use_inference_client = True
            self.api_key = api_key or os.getenv("HF_API_KEY")
            self.model = model
            if self.api_key:
                self.client = InferenceClient(token=self.api_key, model=model)
            else:
                self.client = InferenceClient(model=model)
            logger.info(f"HuggingFaceProvider initialized with InferenceClient: {model}")
        except ImportError:
            # Fallback to requests if huggingface_hub not available
            logger.warning(
                "huggingface_hub not installed. Install with: pip install huggingface_hub. "
                "Falling back to direct HTTP requests (may not work)."
            )
            try:
                import requests
            except ImportError:
                raise ImportError(
                    "Neither huggingface_hub nor requests installed. "
                    "Install with: pip install huggingface_hub"
                )
            self.use_inference_client = False
            self.requests = requests
            self.model = model
            self.api_key = api_key or os.getenv("HF_API_KEY")
            # Try the old endpoint first, will handle 410 errors
            self.api_url = api_url or f"https://api-inference.huggingface.co/models/{model}"
            logger.info(f"HuggingFaceProvider initialized with HTTP requests: {model}")
            if not self.api_key:
                logger.warning(
                    "No HF_API_KEY provided. Many models now require authentication. "
                    "Get a free API key from https://huggingface.co/settings/tokens"
                )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate response using Hugging Face Inference API with retry logic."""
        import time
        
        # Combine system and user prompts
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        # Use InferenceClient if available (recommended method)
        if self.use_inference_client:
            try:
                result = self.client.text_generation(
                    prompt=full_prompt,
                    temperature=temperature,
                    max_new_tokens=max_tokens or 512,
                )
                return result
            except Exception as e:
                logger.error(f"Error with InferenceClient: {str(e)}", exc_info=True)
                raise RuntimeError(
                    f"Hugging Face InferenceClient failed: {str(e)}. "
                    f"Make sure the model '{self.model}' is available and your API key is valid."
                ) from e

        # Fallback to HTTP requests (old method)
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "inputs": full_prompt,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": max_tokens or 512,
                "return_full_text": False,
            },
        }

        # Retry logic for model loading (503 errors)
        max_retries = 3
        retry_delay = 10  # seconds
        result = None
        
        try:
            for attempt in range(max_retries):
                try:
                    response = self.requests.post(
                        self.api_url,
                        headers=headers,
                        json=payload,
                        timeout=60,
                    )

                    # Handle 503 (model loading) with retry
                    if response.status_code == 503:
                        if attempt < max_retries - 1:
                            wait_time = retry_delay * (attempt + 1)
                            logger.info(
                                f"Model is loading (503). Waiting {wait_time} seconds before retry "
                                f"({attempt + 1}/{max_retries})..."
                            )
                            time.sleep(wait_time)
                            continue
                        else:
                            # Last attempt failed, raise the error
                            response.raise_for_status()

                    response.raise_for_status()
                    result = response.json()
                    break  # Success, exit retry loop
                    
                except self.requests.exceptions.HTTPError as e:
                    if e.response.status_code == 503 and attempt < max_retries - 1:
                        # Will retry
                        wait_time = retry_delay * (attempt + 1)
                        logger.info(
                            f"Model is loading (503). Waiting {wait_time} seconds before retry "
                            f"({attempt + 1}/{max_retries})..."
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        # Re-raise to be handled by error handling below
                        raise

            # Handle different response formats
            if result is not None:
                if isinstance(result, list) and len(result) > 0:
                    if "generated_text" in result[0]:
                        return result[0]["generated_text"]
                    elif "text" in result[0]:
                        return result[0]["text"]
                    else:
                        return str(result[0])
                elif isinstance(result, dict):
                    if "generated_text" in result:
                        return result["generated_text"]
                    elif "text" in result:
                        return result["text"]
                else:
                    return str(result)
            
            # This should not be reached, but just in case
            raise RuntimeError("Failed to get response from Hugging Face API after retries")

        except self.requests.exceptions.HTTPError as e:
            if e.response.status_code == 410:
                # Check if response is HTML (endpoint might be deprecated)
                response_text = e.response.text[:200] if hasattr(e.response, 'text') else ""
                is_html_response = "<!doctype html>" in response_text.lower() or "<html" in response_text.lower()
                
                if is_html_response:
                    error_msg = (
                        f"Hugging Face Inference API endpoint appears to be deprecated or changed (410). "
                        f"The free Inference API may no longer be available for model '{self.model}'.\n\n"
                        f"SOLUTIONS:\n"
                        f"1. Get a free Hugging Face API key from https://huggingface.co/settings/tokens\n"
                        f"   Then add HF_API_KEY=your_key_here to your .env file\n\n"
                        f"2. Use OpenAI (paid but reliable):\n"
                        f"   LLM_PROVIDER=openai\n"
                        f"   OPENAI_API_KEY=your_key_here\n\n"
                        f"3. Use mock LLM for testing:\n"
                        f"   LLM_PROVIDER=mock\n\n"
                        f"4. Use a local model with transformers library (requires more setup)"
                    )
                else:
                    # Don't suggest the model that just failed
                    alternatives = []
                    if "dialo" not in self.model.lower():
                        alternatives.append("- microsoft/DialoGPT-medium (conversational)")
                    if "distilgpt2" not in self.model.lower() and "gpt2" not in self.model.lower():
                        alternatives.append("- distilgpt2 (very small, usually available)")
                        alternatives.append("- gpt2 (basic GPT-2 model)")
                    if "flan" not in self.model.lower():
                        alternatives.append("- google/flan-t5-base (smaller T5 model)")
                    alternatives.append("- EleutherAI/gpt-neo-125M (small GPT-Neo)")
                    
                    error_msg = (
                        f"Model endpoint is no longer available (410 Gone). "
                        f"The model '{self.model}' may have been removed or the endpoint changed.\n\n"
                        f"Try these alternative models in your .env file:\n"
                        + "\n".join(alternatives) + "\n\n"
                        f"Or get a free HF_API_KEY from https://huggingface.co/settings/tokens"
                    )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            elif e.response.status_code == 404:
                # Don't suggest the model that just failed
                alternatives = []
                if "dialo" not in self.model.lower():
                    alternatives.append("- microsoft/DialoGPT-medium")
                if "distilgpt2" not in self.model.lower() and "gpt2" not in self.model.lower():
                    alternatives.append("- distilgpt2 (recommended - very reliable)")
                    alternatives.append("- gpt2")
                if "flan" not in self.model.lower():
                    alternatives.append("- google/flan-t5-base")
                alternatives.append("- EleutherAI/gpt-neo-125M")
                
                error_msg = (
                    f"Model not found (404). The model '{self.model}' may not exist or "
                    f"may not be available on Hugging Face Inference API.\n\n"
                    f"Try these alternative models:\n"
                    + "\n".join(alternatives) + "\n\n"
                    f"Update LLM_MODEL in your .env file."
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            elif e.response.status_code == 503:
                error_msg = (
                    f"Model is currently loading (503). The model '{self.model}' is not ready yet. "
                    f"This usually happens on first request - the model needs to be loaded into memory. "
                    f"Wait 30-60 seconds and try again, or use a different model that's already loaded."
                )
                logger.warning(error_msg)
                raise RuntimeError(error_msg) from e
            elif e.response.status_code == 429:
                error_msg = (
                    f"Rate limit exceeded (429). You've made too many requests to Hugging Face API. "
                    f"Wait a few minutes before trying again, or use an API key for higher rate limits."
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            else:
                logger.error(
                    f"HTTP error from Hugging Face API: {e.response.status_code} - {str(e)}",
                    exc_info=True,
                )
                raise
        except Exception as e:
            logger.error(
                f"Error generating response from Hugging Face: {str(e)}", exc_info=True
            )
            raise

    def get_model_name(self) -> str:
        """Get the Hugging Face model name."""
        return self.model


class OpenAIProvider(LLMProvider):
    """OpenAI API implementation of LLMProvider."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
    ):
        """
        Initialize OpenAI provider.

        Args:
            model: OpenAI model name (e.g., 'gpt-3.5-turbo', 'gpt-4').
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY environment variable.
        """
        try:
            import openai
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install openai"
            )

        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model

        if not self.client.api_key:
            raise ValueError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        logger.info(f"OpenAIProvider initialized with model: {model}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate response using OpenAI API."""
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Error generating response from OpenAI: {str(e)}", exc_info=True)
            raise

    def get_model_name(self) -> str:
        """Get the OpenAI model name."""
        return self.model


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing without API calls."""

    def __init__(self, model: str = "mock-model"):
        """
        Initialize mock provider.

        Args:
            model: Mock model name.
        """
        self.model = model
        logger.info(f"MockLLMProvider initialized with model: {model}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate mock response based on retrieved context."""
        import re
        
        # Extract query from user prompt
        query_match = re.search(r"User Query:\s*(.+?)(?=\n\n===|$)", user_prompt, re.DOTALL)
        query = query_match.group(1).strip() if query_match else "unknown query"
        
        # Extract retrieved context sections
        text_section = re.search(r"=== RETRIEVED TEXT ===\s*(.*?)(?=\n\n=== RETRIEVED|$)", user_prompt, re.DOTALL)
        table_section = re.search(r"=== RETRIEVED TABLES ===\s*(.*?)(?=\n\n=== RETRIEVED|$)", user_prompt, re.DOTALL)
        image_section = re.search(r"=== RETRIEVED IMAGES ===\s*(.*?)(?=\n\n=== INSTRUCTIONS|$)", user_prompt, re.DOTALL)
        
        # Extract text chunks and their pages
        text_chunks = []
        if text_section:
            chunk_matches = re.finditer(
                r"\[Text Chunk \d+ - Page (\d+), Source: ([^\]]+)\]\n(.*?)(?=\n\[|$)",
                text_section.group(1),
                re.DOTALL
            )
            for match in chunk_matches:
                text_chunks.append({
                    "page": int(match.group(1)),
                    "source": match.group(2),
                    "content": match.group(3).strip()[:200]  # First 200 chars
                })
        
        # Extract table chunks and their pages
        table_chunks = []
        if table_section:
            table_matches = re.finditer(
                r"\[Table \d+ - Page (\d+), Source: ([^\]]+)\]\n(.*?)(?=\n\[|$)",
                table_section.group(1),
                re.DOTALL
            )
            for match in table_matches:
                table_chunks.append({
                    "page": int(match.group(1)),
                    "source": match.group(2),
                    "info": match.group(3).strip()[:150]
                })
        
        # Extract image chunks and their pages
        image_chunks = []
        if image_section:
            image_matches = re.finditer(
                r"\[Image \d+ - Page (\d+), Source: ([^\]]+)\]\n.*?Image Path: ([^\n]+)",
                image_section.group(1),
                re.DOTALL
            )
            for match in image_matches:
                image_chunks.append({
                    "page": int(match.group(1)),
                    "source": match.group(2),
                    "path": match.group(3)
                })
        
        # Build a meaningful summary from the context
        summary_parts = []
        citations = []
        
        if text_chunks:
            summary_parts.append(f"Based on the retrieved text content, here are the main findings related to '{query}':")
            for chunk in text_chunks[:3]:  # Use first 3 chunks
                summary_parts.append(f"\n- From page {chunk['page']}: {chunk['content']}")
                citations.append(f"- Page {chunk['page']}, modality: text")
        
        if table_chunks:
            summary_parts.append(f"\n\nRelevant tables found:")
            for chunk in table_chunks[:2]:  # Use first 2 tables
                summary_parts.append(f"\n- Table on page {chunk['page']}: {chunk['info']}")
                citations.append(f"- Page {chunk['page']}, modality: table")
        
        if image_chunks:
            summary_parts.append(f"\n\nRelevant images found:")
            for chunk in image_chunks[:2]:  # Use first 2 images
                summary_parts.append(f"\n- Image on page {chunk['page']} (from {chunk['source']})")
                citations.append(f"- Page {chunk['page']}, modality: image")
        
        if not summary_parts:
            summary_parts.append(
                f"Based on the query '{query}', I found the following information in the retrieved context."
            )
        
        # Format response - check if this is a fallback (model name indicates fallback)
        is_fallback = self.model == "fallback-mock"
        note_message = ""
        if is_fallback:
            note_message = (
                "\n\n⚠️ Note: This is a fallback response because the configured LLM provider failed. "
                "The Hugging Face API may be unavailable, the model may need to load, or there may be rate limits. "
                "Check the logs for the specific error. For production, consider using OpenAI or a local LLM."
            )
        else:
            note_message = (
                "\n\nℹ️ Note: This is a mock response (LLM_PROVIDER=mock). "
                "For real LLM responses, configure OpenAI or Hugging Face in your .env file."
            )
        
        # Format response
        response = f"""SUMMARY:
{"".join(summary_parts)}{note_message}

CITATIONS:
{chr(10).join(citations) if citations else "- No citations available"}"""
        
        return response

    def get_model_name(self) -> str:
        """Get the mock model name."""
        return self.model
