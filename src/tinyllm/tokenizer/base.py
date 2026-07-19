"""
Abstract base class for tokenizers.

Defines the interface that all TinyLLM tokenizers must implement.
"""

from abc import ABC, abstractmethod
from typing import Dict, List


class Tokenizer(ABC):
    """
    Abstract base tokenizer.

    All tokenizers must implement encode, decode, and vocabulary inspection.
    """

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        """
        Convert text into a sequence of token IDs.

        Args:
            text: Input text (Unicode string).

        Returns:
            List of integer token IDs.
        """

    @abstractmethod
    def decode(self, tokens: List[int]) -> str:
        """
        Convert a sequence of token IDs back into text.

        Args:
            tokens: List of integer token IDs.

        Returns:
            Decoded text (Unicode string).

        Raises:
            ValueError: If any token ID is outside the valid range.
        """

    @abstractmethod
    def get_vocab(self) -> Dict[str, int]:
        """
        Get the tokenizer's vocabulary.

        Returns:
            Dictionary mapping token strings to their IDs.
        """

    @abstractmethod
    def get_vocab_size(self) -> int:
        """
        Get the size of the vocabulary.

        Returns:
            Number of tokens in the vocabulary.
        """

    def __len__(self) -> int:
        """Return vocabulary size (supports len(tokenizer))."""
        return self.get_vocab_size()
