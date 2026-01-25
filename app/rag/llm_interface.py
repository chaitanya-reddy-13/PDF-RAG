"""Abstract interface for LLM providers."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a response from the LLM.

        Args:
            system_prompt: System role/prompt defining the AI's behavior.
            user_prompt: User query and context.
            temperature: Sampling temperature (0.0 to 2.0). Higher values make output more random.
            max_tokens: Maximum number of tokens to generate. If None, uses provider default.

        Returns:
            Generated text response from the LLM.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """
        Get the name of the LLM model being used.

        Returns:
            Model name as a string.
        """
        pass



