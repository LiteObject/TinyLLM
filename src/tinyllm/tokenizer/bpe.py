"""
Byte Pair Encoding (BPE) tokenizer.

Learns subword vocabulary by iteratively merging the most frequent adjacent token pairs.
"""

from collections import Counter
from typing import Dict, List, Tuple

from .base import Tokenizer
from .vocab import (
    UNK_ID,
    UNK_TOKEN,
    create_reverse_vocab,
    get_base_characters,
    validate_token_id,
)


class BPETokenizer(Tokenizer):
    """
    Byte Pair Encoding tokenizer.

    Constructs a subword vocabulary by iteratively merging the most frequent
    adjacent token pairs in a training corpus.
    """

    def __init__(self, corpus: str, target_vocab_size: int):
        """
        Initialize and train a BPE tokenizer on a corpus.

        Args:
            corpus: Training corpus (text string).
            target_vocab_size: Desired vocabulary size.

        Raises:
            ValueError: If target_vocab_size is less than the base vocabulary size.
        """
        self.corpus = corpus
        self.target_vocab_size = target_vocab_size

        # Build base vocabulary: <UNK> + sorted unique characters
        base_chars = get_base_characters(corpus)
        self.vocab = {UNK_TOKEN: UNK_ID}
        for idx, char in enumerate(base_chars, start=1):
            self.vocab[char] = idx

        base_vocab_size = len(self.vocab)
        if target_vocab_size < base_vocab_size:
            raise ValueError(
                f"target_vocab_size ({target_vocab_size}) must be >= "
                f"base vocabulary size ({base_vocab_size})"
            )

        # Learn merge rules
        self.merges: List[Tuple[str, str]] = []
        self._train()

        # Build reverse vocabulary for decoding
        self.reverse_vocab = create_reverse_vocab(self.vocab)

    def _train(self) -> None:
        """
        Train the BPE tokenizer by iteratively merging token pairs.

        Starts with character-level tokens and repeatedly merges the most
        frequent adjacent pair until target_vocab_size is reached.
        Ties are broken lexicographically on the pair tuple.
        """
        # Tokenize corpus at character level
        tokens = list(self.corpus)

        while len(self.vocab) < self.target_vocab_size:
            # Count adjacent pairs
            pair_counts = Counter(zip(tokens[:-1], tokens[1:]))

            if not pair_counts:
                # No pairs left to merge
                break

            # Find most frequent pair; break ties lexicographically
            best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))

            # Create merged token
            merged_token = best_pair[0] + best_pair[1]

            # Add to vocabulary and record merge rule
            self.vocab[merged_token] = len(self.vocab)
            self.merges.append(best_pair)

            # Apply merge to token sequence
            tokens = self._apply_merge(tokens, best_pair, merged_token)

    def _apply_merge(
        self,
        tokens: List[str],
        pair: Tuple[str, str],
        merged_token: str,
    ) -> List[str]:
        """
        Apply a single merge rule to a token sequence.

        Args:
            tokens: Current token sequence.
            pair: Pair of adjacent tokens to merge.
            merged_token: The merged token string.

        Returns:
            Token sequence with all instances of the pair merged.
        """
        result = []
        i = 0

        while i < len(tokens):
            # Check if current and next token form the target pair
            if (
                i < len(tokens) - 1
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):
                result.append(merged_token)
                i += 2  # Skip both tokens
            else:
                result.append(tokens[i])
                i += 1

        return result

    def encode(self, text: str) -> List[int]:
        """
        Encode text using learned BPE merges.

        Unknown characters (not in base vocabulary) are mapped to <UNK> (ID 0).

        Args:
            text: Input text.

        Returns:
            List of token IDs.
        """
        # Start with character-level tokenization
        tokens = []
        for char in text:
            if char in self.vocab:
                tokens.append(char)
            else:
                tokens.append(UNK_TOKEN)

        # Apply learned merges in order
        for pair in self.merges:
            merged_token = pair[0] + pair[1]
            tokens = self._apply_merge(tokens, pair, merged_token)

        # Convert tokens to IDs
        return [self.vocab[token] for token in tokens]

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
        decoded_tokens = []

        for token_id in tokens:
            validate_token_id(token_id, len(self.vocab))
            decoded_tokens.append(self.reverse_vocab[token_id])

        return "".join(decoded_tokens)

    def get_vocab(self) -> Dict[str, int]:
        """
        Get the BPE vocabulary.

        Returns:
            Dictionary mapping tokens (including merged subwords) to IDs.
        """
        return self.vocab.copy()

    def get_vocab_size(self) -> int:
        """
        Get the vocabulary size.

        Returns:
            Number of tokens in the vocabulary.
        """
        return len(self.vocab)

    def get_merges(self) -> List[Tuple[str, str]]:
        """
        Get the learned merge rules in order.

        Returns:
            List of (token_a, token_b) pairs in the order they were merged.
        """
        return self.merges.copy()

    def trace_encoding(self, text: str) -> List[Tuple[int, List[str]]]:
        """
        Trace the BPE encoding process step by step.

        Useful for educational visualization of how merges are applied.

        Args:
            text: Input text to encode.

        Returns:
            List of (merge_index, token_sequence) tuples showing the token
            sequence after each merge. merge_index=-1 represents the initial
            character-level tokenization.
        """
        # Start with character-level tokenization
        tokens = []
        for char in text:
            if char in self.vocab:
                tokens.append(char)
            else:
                tokens.append(UNK_TOKEN)

        trace = [(-1, tokens.copy())]

        # Apply learned merges in order
        for merge_idx, pair in enumerate(self.merges):
            merged_token = pair[0] + pair[1]
            old_tokens = tokens
            tokens = self._apply_merge(tokens, pair, merged_token)

            # Only record if merge was applied
            if tokens != old_tokens:
                trace.append((merge_idx, tokens.copy()))

        return trace
