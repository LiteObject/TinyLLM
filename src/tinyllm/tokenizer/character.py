"""
Character-level tokenizer.

Maps each unique Unicode character to a token ID.
"""

from typing import Dict, List

from .base import Tokenizer
from .vocab import (
    UNK_ID,
    build_character_vocab,
    create_reverse_vocab,
    validate_token_id,
)


class CharacterTokenizer(Tokenizer):
    """
    Character-level tokenizer.

    Each unique character in the training corpus is assigned a unique token ID.
    Unknown characters (not in the vocabulary) are mapped to <UNK> (ID 0).
    """

    def __init__(self, corpus: str):
        """
        Initialize a character tokenizer from a corpus.

        Args:
            corpus: Training corpus (text string).
        """
        self.vocab = build_character_vocab(corpus)
        self.reverse_vocab = create_reverse_vocab(self.vocab)

    def encode(self, text: str) -> List[int]:
        """
        Encode text as a sequence of character token IDs.

        Unknown characters (not in vocabulary) are mapped to <UNK> (ID 0).

        Args:
            text: Input text.

        Returns:
            List of token IDs.
        """
        return [self.vocab.get(char, UNK_ID) for char in text]

    def decode(self, tokens: List[int]) -> str:
        """
        Decode a sequence of token IDs back to text.

        Args:
            tokens: List of token IDs.

        Returns:
            Decoded text.

        Raises:
            ValueError: If any token ID is outside the valid range.
        """
        decoded_chars = []

        for token_id in tokens:
            validate_token_id(token_id, len(self.vocab))
            decoded_chars.append(self.reverse_vocab[token_id])

        return "".join(decoded_chars)

    def get_vocab(self) -> Dict[str, int]:
        """
        Get the character vocabulary.

        Returns:
            Dictionary mapping characters to token IDs.
        """
        return self.vocab.copy()

    def get_vocab_size(self) -> int:
        """
        Get the vocabulary size.

        Returns:
            Number of tokens in the vocabulary.
        """
        return len(self.vocab)
