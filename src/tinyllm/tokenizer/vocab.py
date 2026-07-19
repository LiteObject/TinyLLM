"""
Vocabulary utilities for tokenizers.

Provides shared logic for managing token IDs, unknown tokens, and vocabulary validation.
"""

from typing import Dict, List

# Reserve ID 0 for the unknown token
UNK_TOKEN = "<UNK>"
UNK_ID = 0


def build_character_vocab(corpus: str) -> Dict[str, int]:
    """
    Build a deterministic character vocabulary from a corpus.

    Args:
        corpus: Text corpus to extract characters from.

    Returns:
        Dictionary mapping each unique character to a token ID.
        ID 0 is reserved for <UNK>. Character IDs are assigned
        in sorted order starting from ID 1.
    """
    unique_chars = sorted(set(corpus))
    vocab = {UNK_TOKEN: UNK_ID}

    for idx, char in enumerate(unique_chars, start=1):
        vocab[char] = idx

    return vocab


def validate_token_id(token_id: int, vocab_size: int) -> None:
    """
    Validate that a token ID is within the valid range.

    Args:
        token_id: Token ID to validate.
        vocab_size: Size of the vocabulary.

    Raises:
        ValueError: If token ID is outside [0, vocab_size - 1].
    """
    if token_id < 0 or token_id >= vocab_size:
        raise ValueError(
            f"Token ID {token_id} is outside valid range [0, {vocab_size - 1}]"
        )


def create_reverse_vocab(vocab: Dict[str, int]) -> Dict[int, str]:
    """
    Create a reverse vocabulary mapping from IDs to tokens.

    Args:
        vocab: Forward vocabulary (token -> ID).

    Returns:
        Reverse vocabulary (ID -> token).
    """
    return {token_id: token for token, token_id in vocab.items()}


def get_base_characters(corpus: str) -> List[str]:
    """
    Extract unique characters from a corpus for BPE initialization.

    Args:
        corpus: Text corpus.

    Returns:
        Sorted list of unique characters (excluding <UNK>).
    """
    return sorted(set(corpus))
