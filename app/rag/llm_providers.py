"""Concrete LLM provider implementations."""

import os
from typing import Optional

from loguru import logger

from app.rag.llm_interface import LLMProvider


class HuggingFaceProvider(LLMProvider):
    """Hugging Face Inference API implementation (free tier available)."""

    def __init__(
        self,
        model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
    ):
        """
        Initialize Hugging Face provider.

        Args:
            model: Hugging Face model name (e.g., 'mistralai/Mistral-7B-Instruct-v0.2').
            api_key: Hugging Face API token. If None, reads from HF_API_KEY environment variable.
            api_url: Custom API URL. If None, uses Hugging Face Inference API.
        """
        try:
            import requests
        except ImportError:
            raise ImportError(
                "requests package not installed. Install with: pip install requests"
            )

        self.requests = requests
        self.model = model
        self.api_key = api_key or os.getenv("HF_API_KEY")
        self.api_url = api_url or f"https://api-inference.huggingface.co/models/{model}"

        logger.info(f"HuggingFaceProvider initialized with model: {model}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate response using Hugging Face Inference API."""
        try:
            # Combine system and user prompts
            full_prompt = f"{system_prompt}\n\n{user_prompt}"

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

            response = self.requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=60,
            )

            response.raise_for_status()
            result = response.json()

            # Handle different response formats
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
        """Generate mock response."""
        return (
            f"[Mock Response]\n\n"
            f"System: {system_prompt[:100]}...\n\n"
            f"User: {user_prompt[:100]}...\n\n"
            f"This is a mock response. In production, this would be generated by {self.model}."
        )

    def get_model_name(self) -> str:
        """Get the mock model name."""
        return self.model
