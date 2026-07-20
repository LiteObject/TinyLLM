"""Single-head self-attention for TinyLLM."""

import math
import random
from collections.abc import Sequence
from numbers import Real


class SingleHeadSelfAttention:
    """Compute one unmasked self-attention head with nested-list matrices."""

    def __init__(
        self,
        input_dim: int,
        key_dim: int,
        value_dim: int,
        seed: int = 0,
    ) -> None:
        """Validate configuration and initialize Q, K, and V projections."""
        input_dim = self._require_integer(input_dim, "input_dim")
        key_dim = self._require_integer(key_dim, "key_dim")
        value_dim = self._require_integer(value_dim, "value_dim")
        seed = self._require_integer(seed, "seed")

        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if key_dim <= 0:
            raise ValueError("key_dim must be positive")
        if value_dim <= 0:
            raise ValueError("value_dim must be positive")
        if seed < 0:
            raise ValueError("seed must be non-negative")

        self._input_dim = input_dim
        self._key_dim = key_dim
        self._value_dim = value_dim

        generator = random.Random(seed)
        self._query_weights = self._build_weights(generator, input_dim, key_dim)
        self._key_weights = self._build_weights(generator, input_dim, key_dim)
        self._value_weights = self._build_weights(generator, input_dim, value_dim)

    @staticmethod
    def _require_integer(value: object, parameter_name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{parameter_name} must be an integer other than bool")
        return int(value)

    @staticmethod
    def _require_boolean(value: object, parameter_name: str) -> bool:
        if type(value) is not bool:
            raise TypeError(f"{parameter_name} must be a boolean")
        return value

    @staticmethod
    def _build_weights(
        generator: random.Random,
        row_count: int,
        column_count: int,
    ) -> list[list[float]]:
        return [
            [generator.uniform(-0.02, 0.02) for _ in range(column_count)]
            for _ in range(row_count)
        ]

    @property
    def input_dim(self) -> int:
        """Return the input feature dimension."""
        return self._input_dim

    @property
    def key_dim(self) -> int:
        """Return the query and key projection dimension."""
        return self._key_dim

    @property
    def value_dim(self) -> int:
        """Return the value projection and output dimension."""
        return self._value_dim

    def get_query_weights(self) -> list[list[float]]:
        """Return a deep copy of the query projection matrix."""
        return [row.copy() for row in self._query_weights]

    def get_key_weights(self) -> list[list[float]]:
        """Return a deep copy of the key projection matrix."""
        return [row.copy() for row in self._key_weights]

    def get_value_weights(self) -> list[list[float]]:
        """Return a deep copy of the value projection matrix."""
        return [row.copy() for row in self._value_weights]

    @staticmethod
    def _is_matrix_sequence(value: object) -> bool:
        return isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        )

    def _normalize_embeddings(self, embeddings: object) -> list[list[float]]:
        if not self._is_matrix_sequence(embeddings):
            raise TypeError("embeddings must be a finite non-text sequence of rows")

        normalized: list[list[float]] = []
        for row_index, row in enumerate(embeddings):
            if not self._is_matrix_sequence(row):
                raise TypeError(
                    f"embedding row {row_index} must be a finite non-text sequence"
                )
            if len(row) != self._input_dim:
                raise ValueError(
                    f"embedding row {row_index} must contain exactly "
                    f"{self._input_dim} values"
                )

            normalized_row: list[float] = []
            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(
                        f"embedding value at ({row_index}, {column_index}) "
                        "must be a real number other than bool"
                    )
                try:
                    numeric_value = float(value)
                except (OverflowError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"embedding value at ({row_index}, {column_index}) "
                        "must be finite"
                    ) from error
                if not math.isfinite(numeric_value):
                    raise ValueError(
                        f"embedding value at ({row_index}, {column_index}) "
                        "must be finite"
                    )
                normalized_row.append(numeric_value)
            normalized.append(normalized_row)

        return normalized

    @staticmethod
    def _checked_multiply(left: float, right: float, operation: str) -> float:
        try:
            result = left * right
        except OverflowError as error:
            raise ValueError(f"non-finite {operation} arithmetic") from error
        if not math.isfinite(result):
            raise ValueError(f"non-finite {operation} arithmetic")
        return result

    @staticmethod
    def _checked_add(left: float, right: float, operation: str) -> float:
        try:
            result = left + right
        except OverflowError as error:
            raise ValueError(f"non-finite {operation} arithmetic") from error
        if not math.isfinite(result):
            raise ValueError(f"non-finite {operation} arithmetic")
        return result

    @staticmethod
    def _checked_subtract(left: float, right: float, operation: str) -> float:
        try:
            result = left - right
        except OverflowError as error:
            raise ValueError(f"non-finite {operation} arithmetic") from error
        if not math.isfinite(result):
            raise ValueError(f"non-finite {operation} arithmetic")
        return result

    def _project_matrix(
        self,
        embeddings: list[list[float]],
        weights: list[list[float]],
        output_dim: int,
    ) -> list[list[float]]:
        projected: list[list[float]] = []
        for row in embeddings:
            projected_row: list[float] = []
            for output_index in range(output_dim):
                total = 0.0
                for input_index, input_value in enumerate(row):
                    product = self._checked_multiply(
                        input_value,
                        weights[input_index][output_index],
                        "projection",
                    )
                    total = self._checked_add(total, product, "projection")
                projected_row.append(total)
            projected.append(projected_row)
        return projected

    def _project_normalized(
        self,
        embeddings: list[list[float]],
    ) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
        query = self._project_matrix(embeddings, self._query_weights, self._key_dim)
        key = self._project_matrix(embeddings, self._key_weights, self._key_dim)
        value = self._project_matrix(embeddings, self._value_weights, self._value_dim)
        return query, key, value

    def _compute_scores_normalized(
        self,
        query: list[list[float]],
        key: list[list[float]],
    ) -> list[list[float]]:
        try:
            scale = math.sqrt(self._key_dim)
        except (OverflowError, ValueError) as error:
            raise ValueError("key dimension scaling is non-finite") from error
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("key dimension scaling is non-finite")

        scores: list[list[float]] = []
        for query_row in query:
            score_row: list[float] = []
            for key_row in key:
                total = 0.0
                for query_value, key_value in zip(query_row, key_row):
                    product = self._checked_multiply(
                        query_value,
                        key_value,
                        "score",
                    )
                    total = self._checked_add(total, product, "score")
                score = total / scale
                if not math.isfinite(score):
                    raise ValueError("non-finite score arithmetic")
                score_row.append(score)
            scores.append(score_row)
        return scores

    def _compute_attention_weights_from_scores(
        self,
        scores: list[list[float]],
        causal: bool,
    ) -> list[list[float]]:
        weights: list[list[float]] = []
        for query_index, score_row in enumerate(scores):
            allowed_scores = score_row[: query_index + 1] if causal else score_row
            maximum = max(allowed_scores)
            if not math.isfinite(maximum):
                raise ValueError("non-finite score maximum")

            exponentials: list[float] = []
            for score in allowed_scores:
                shifted_score = self._checked_subtract(score, maximum, "softmax shift")
                try:
                    exponential = math.exp(shifted_score)
                except (OverflowError, ValueError) as error:
                    raise ValueError("non-finite softmax exponential") from error
                if not math.isfinite(exponential):
                    raise ValueError("non-finite softmax exponential")
                exponentials.append(exponential)

            denominator = 0.0
            for exponential in exponentials:
                denominator = self._checked_add(
                    denominator, exponential, "softmax denominator"
                )
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise ValueError("softmax denominator must be finite and positive")

            weight_row = [0.0] * len(score_row) if causal else []
            for key_index, exponential in enumerate(exponentials):
                weight = exponential / denominator
                if not math.isfinite(weight) or weight < 0.0:
                    raise ValueError("non-finite softmax weight")
                if causal:
                    weight_row[key_index] = weight
                else:
                    weight_row.append(weight)
            weights.append(weight_row)
        return weights

    def _compute_output(
        self,
        weights: list[list[float]],
        values: list[list[float]],
    ) -> list[list[float]]:
        output: list[list[float]] = []
        for weight_row in weights:
            output_row: list[float] = []
            for value_index in range(self._value_dim):
                total = 0.0
                for key_index, weight in enumerate(weight_row):
                    product = self._checked_multiply(
                        weight,
                        values[key_index][value_index],
                        "output",
                    )
                    total = self._checked_add(total, product, "output")
                output_row.append(total)
            output.append(output_row)
        return output

    def project(
        self,
        embeddings: Sequence[Sequence[float]],
    ) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
        """Return fresh query, key, and value projections for ``embeddings``."""
        normalized = self._normalize_embeddings(embeddings)
        return self._project_normalized(normalized)

    def compute_scores(
        self, embeddings: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        """Return the unmasked scaled query-key score matrix."""
        normalized = self._normalize_embeddings(embeddings)
        query, key, _ = self._project_normalized(normalized)
        return self._compute_scores_normalized(query, key)

    def compute_attention_weights(
        self,
        embeddings: Sequence[Sequence[float]],
        *,
        causal: bool = False,
    ) -> list[list[float]]:
        """Return stable attention weights with optional causal masking."""
        causal = self._require_boolean(causal, "causal")
        normalized = self._normalize_embeddings(embeddings)
        query, key, _ = self._project_normalized(normalized)
        scores = self._compute_scores_normalized(query, key)
        return self._compute_attention_weights_from_scores(scores, causal)

    def forward(
        self,
        embeddings: Sequence[Sequence[float]],
        *,
        causal: bool = False,
    ) -> list[list[float]]:
        """Return weighted value projections with optional causal masking."""
        causal = self._require_boolean(causal, "causal")
        normalized = self._normalize_embeddings(embeddings)
        query, key, value = self._project_normalized(normalized)
        scores = self._compute_scores_normalized(query, key)
        weights = self._compute_attention_weights_from_scores(scores, causal)
        return self._compute_output(weights, value)
