"""Token and learned absolute positional embeddings for TinyLLM."""

import random
from typing import Sequence


class EmbeddingLayer:
    """Store token and absolute positional embedding tables."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        max_context_length: int,
        seed: int = 0,
    ) -> None:
        """Validate dimensions and initialize token rows before position rows."""
        vocab_size = self._require_integer(vocab_size, "vocab_size")
        embedding_dim = self._require_integer(embedding_dim, "embedding_dim")
        max_context_length = self._require_integer(
            max_context_length, "max_context_length"
        )
        seed = self._require_integer(seed, "seed")

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if max_context_length <= 0:
            raise ValueError("max_context_length must be positive")
        if seed < 0:
            raise ValueError("seed must be non-negative")

        self._vocab_size = vocab_size
        self._embedding_dim = embedding_dim
        self._max_context_length = max_context_length

        generator = random.Random(seed)
        self._token_table = self._build_table(generator, vocab_size, embedding_dim)
        self._position_table = self._build_table(
            generator, max_context_length, embedding_dim
        )

    @staticmethod
    def _require_integer(value: object, parameter_name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{parameter_name} must be an integer other than bool")
        return int(value)

    @staticmethod
    def _build_table(
        generator: random.Random,
        row_count: int,
        embedding_dim: int,
    ) -> list[list[float]]:
        return [
            [generator.uniform(-0.02, 0.02) for _ in range(embedding_dim)]
            for _ in range(row_count)
        ]

    def _validate_token_id(self, token_id: object) -> int:
        token_id = self._require_integer(token_id, "token_id")
        if token_id < 0 or token_id >= self._vocab_size:
            raise ValueError(
                f"token_id {token_id} is outside valid range "
                f"[0, {self._vocab_size - 1}]"
            )
        return token_id

    def _validate_position(self, position: object) -> int:
        position = self._require_integer(position, "position")
        if position < 0 or position >= self._max_context_length:
            raise ValueError(
                f"position {position} is outside valid range "
                f"[0, {self._max_context_length - 1}]"
            )
        return position

    @property
    def vocab_size(self) -> int:
        """Return the configured number of token rows."""
        return self._vocab_size

    @property
    def embedding_dim(self) -> int:
        """Return the configured number of values in each row."""
        return self._embedding_dim

    @property
    def max_context_length(self) -> int:
        """Return the configured number of absolute position rows."""
        return self._max_context_length

    def lookup_token(self, token_id: int) -> list[float]:
        """Return a defensive copy of the token row for ``token_id``."""
        token_id = self._validate_token_id(token_id)
        return self._token_table[token_id].copy()

    def lookup_position(self, position: int) -> list[float]:
        """Return a defensive copy of the absolute position row."""
        position = self._validate_position(position)
        return self._position_table[position].copy()

    def get_token_table(self) -> list[list[float]]:
        """Return a deep copy of the row-major token table."""
        return [row.copy() for row in self._token_table]

    def get_position_table(self) -> list[list[float]]:
        """Return a deep copy of the row-major position table."""
        return [row.copy() for row in self._position_table]

    def embed(self, token_ids: Sequence[int]) -> list[list[float]]:
        """Return token rows plus zero-based absolute position rows."""
        token_id_list = list(token_ids)
        sequence_length = len(token_id_list)
        if sequence_length > self._max_context_length:
            raise ValueError(
                "token sequence length "
                f"{sequence_length} exceeds max_context_length "
                f"{self._max_context_length}"
            )

        validated_token_ids = [
            self._validate_token_id(token_id) for token_id in token_id_list
        ]

        return [
            [
                token_value + position_value
                for token_value, position_value in zip(
                    self._token_table[token_id],
                    self._position_table[position],
                )
            ]
            for position, token_id in enumerate(validated_token_ids)
        ]
