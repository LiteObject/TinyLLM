"""Focused tests for the Phase 2 embedding layer and R5 acceptance criteria."""

import ast
import random
import sys
from pathlib import Path

import pytest

# Add src to path for test-local imports (src/ layout without installed package)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.embeddings import EmbeddingLayer


def test_tables_have_row_major_shapes_and_float_values():
    """R5.1, R5.2, R5.7 — Tables expose the configured nested-list shapes."""
    layer = EmbeddingLayer(
        vocab_size=3,
        embedding_dim=4,
        max_context_length=5,
        seed=11,
    )

    assert (layer.vocab_size, layer.embedding_dim, layer.max_context_length) == (
        3,
        4,
        5,
    )
    token_table = layer.get_token_table()
    position_table = layer.get_position_table()
    assert type(token_table) is list
    assert type(position_table) is list
    assert len(token_table) == 3
    assert len(position_table) == 5
    assert all(type(row) is list for row in token_table)
    assert all(type(row) is list for row in position_table)
    assert all(len(row) == 4 for row in token_table)
    assert all(len(row) == 4 for row in position_table)
    assert all(type(value) is float for row in token_table for value in row)
    assert all(type(value) is float for row in position_table for value in row)


@pytest.mark.parametrize(
    "property_name",
    [
        "vocab_size",
        "embedding_dim",
        "max_context_length",
    ],
)
def test_dimension_properties_are_read_only(property_name):
    """R5.7 — Dimension visibility does not expose mutable properties."""
    layer = EmbeddingLayer(2, 3, 4)

    with pytest.raises(AttributeError):
        setattr(layer, property_name, 99)


def test_lookup_values_match_tables_and_are_defensive_copies():
    """R5.1, R5.2, R5.7 — Lookups match rows without exposing table storage."""
    layer = EmbeddingLayer(3, 4, 5, seed=12)
    token_table = layer.get_token_table()
    position_table = layer.get_position_table()

    assert layer.lookup_token(1) == token_table[1]
    assert layer.lookup_position(2) == position_table[2]

    token_table[1][0] += 1.0
    position_table[2][0] += 1.0
    token_row = layer.lookup_token(1)
    position_row = layer.lookup_position(2)
    token_row[0] += 1.0
    position_row[0] += 1.0

    assert layer.lookup_token(1) != token_table[1]
    assert layer.lookup_position(2) != position_table[2]
    assert layer.lookup_token(1)[0] != token_row[0]
    assert layer.lookup_position(2)[0] != position_row[0]


def test_embed_applies_exact_element_wise_token_plus_position_sum():
    """R5.3 — Every output value follows X[t][d] = E[token][d] + P[t][d]."""
    layer = EmbeddingLayer(3, 4, 5, seed=13)
    token_table = layer.get_token_table()
    position_table = layer.get_position_table()
    token_ids = [2, 0, 1]

    expected = [
        [
            token_table[token_id][dimension] + position_table[position][dimension]
            for dimension in range(layer.embedding_dim)
        ]
        for position, token_id in enumerate(token_ids)
    ]

    result = layer.embed(token_ids)
    assert result == expected
    assert type(result) is list
    assert all(type(row) is list for row in result)
    assert len(result) == len(token_ids)
    assert all(len(row) == layer.embedding_dim for row in result)


def test_embed_restarts_at_position_zero_for_each_sequence():
    """R5.2, R5.3 — Absolute position zero is reused for every input."""
    layer = EmbeddingLayer(3, 3, 4, seed=14)
    position_zero = layer.lookup_position(0)
    token_table = layer.get_token_table()

    first_sequence = layer.embed([0, 1])
    second_sequence = layer.embed([2, 1])
    expected_first_row = [
        value + position_zero[index] for index, value in enumerate(token_table[0])
    ]
    expected_second_row = [
        value + position_zero[index] for index, value in enumerate(token_table[2])
    ]

    assert first_sequence[0] == expected_first_row
    assert second_sequence[0] == expected_second_row
    assert layer.embed([1])[0] == layer.embed([1, 0])[0]


def test_empty_input_returns_empty_matrix():
    """R5.4 — Empty input succeeds without consuming a position row."""
    layer = EmbeddingLayer(2, 3, 1, seed=15)

    assert layer.embed([]) == []
    assert layer.embed(()) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"vocab_size": True},
        {"embedding_dim": False},
        {"max_context_length": 1.5},
        {"vocab_size": "3"},
    ],
)
def test_invalid_configuration_types_raise_type_error(overrides):
    """R5.1, R5.2 — Dimensions reject non-bool integer values."""
    configuration = {
        "vocab_size": 3,
        "embedding_dim": 4,
        "max_context_length": 5,
    }
    configuration.update(overrides)

    with pytest.raises(TypeError):
        EmbeddingLayer(**configuration)


@pytest.mark.parametrize(
    "overrides",
    [
        {"vocab_size": 0},
        {"embedding_dim": -1},
        {"max_context_length": 0},
    ],
)
def test_invalid_configuration_values_raise_value_error(overrides):
    """R5.1, R5.2 — Dimensions must be positive."""
    configuration = {
        "vocab_size": 3,
        "embedding_dim": 4,
        "max_context_length": 5,
    }
    configuration.update(overrides)

    with pytest.raises(ValueError):
        EmbeddingLayer(**configuration)


@pytest.mark.parametrize("seed", [True, 1.5, "0"])
def test_invalid_seed_types_raise_type_error(seed):
    """Initialization policy — Seed must be a non-bool integer."""
    with pytest.raises(TypeError):
        EmbeddingLayer(2, 3, 4, seed=seed)


def test_negative_seed_raises_value_error():
    """Initialization policy — Seed values below zero are rejected."""
    with pytest.raises(ValueError):
        EmbeddingLayer(2, 3, 4, seed=-1)


@pytest.mark.parametrize("token_id", [True, False, 1.0, "1", None])
def test_lookup_and_embed_reject_non_integer_token_ids(token_id):
    """R5.5 — Token lookup and embed reject non-integer IDs, including bool."""
    layer = EmbeddingLayer(3, 2, 4)

    with pytest.raises(TypeError):
        layer.lookup_token(token_id)
    with pytest.raises(TypeError):
        layer.embed([token_id])


@pytest.mark.parametrize("token_id", [-1, 3])
def test_token_id_bounds_raise_value_error_in_lookup_and_embed(token_id):
    """R5.5 — Negative and out-of-range token IDs raise ValueError."""
    layer = EmbeddingLayer(3, 2, 4)

    with pytest.raises(ValueError):
        layer.lookup_token(token_id)
    with pytest.raises(ValueError):
        layer.embed([token_id])


@pytest.mark.parametrize("position", [True, False, 1.0, "1", None])
def test_lookup_position_rejects_non_integer_positions(position):
    """R5.2 — Position lookup rejects non-integer positions, including bool."""
    layer = EmbeddingLayer(3, 2, 4)

    with pytest.raises(TypeError):
        layer.lookup_position(position)


@pytest.mark.parametrize("position", [-1, 4])
def test_position_bounds_raise_value_error(position):
    """R5.2 — Positions outside the fixed table range raise ValueError."""
    layer = EmbeddingLayer(3, 2, 4)

    with pytest.raises(ValueError):
        layer.lookup_position(position)


def test_context_overflow_raises_without_truncation_or_padding():
    """R5.6 — Sequences longer than the configured context are rejected."""
    layer = EmbeddingLayer(3, 2, 2)

    with pytest.raises(ValueError):
        layer.embed([0, 1, 2])
    assert len(layer.embed([0, 1])) == 2


def test_seeded_initialization_is_deterministic_and_uses_token_then_position_order():
    """R5.7 — Local seeded initialization is repeatable and row ordered."""
    seed = 16
    layer = EmbeddingLayer(2, 3, 2, seed=seed)
    expected_generator = random.Random(seed)
    expected_token_table = [
        [expected_generator.uniform(-0.02, 0.02) for _ in range(3)] for _ in range(2)
    ]
    expected_position_table = [
        [expected_generator.uniform(-0.02, 0.02) for _ in range(3)] for _ in range(2)
    ]

    assert layer.get_token_table() == expected_token_table
    assert layer.get_position_table() == expected_position_table
    assert all(
        -0.02 <= value <= 0.02
        for table in (expected_token_table, expected_position_table)
        for row in table
        for value in row
    )


def test_same_seed_is_independent_of_global_random_state():
    """R5.7 — Embedding construction does not read or mutate global random state."""
    original_state = random.getstate()
    try:
        random.seed(17)
        state_before = random.getstate()
        first = EmbeddingLayer(2, 3, 4, seed=18)
        state_after = random.getstate()

        random.seed(999)
        second = EmbeddingLayer(2, 3, 4, seed=18)

        assert state_after == state_before
        assert first.get_token_table() == second.get_token_table()
        assert first.get_position_table() == second.get_position_table()
    finally:
        random.setstate(original_state)


def test_embedding_module_has_only_standard_library_runtime_imports():
    """R5.7 — The implementation has no NumPy, PyTorch, or tensor dependency."""
    module_path = Path(EmbeddingLayer.__module__.replace(".", "/") + ".py")
    module_source = (Path(__file__).parent.parent / "src" / module_path).read_text()
    module = ast.parse(module_source)
    imported_roots = set()

    for node in module.body:
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots <= {"random", "typing"}
