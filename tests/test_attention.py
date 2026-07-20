"""Focused tests for Phase 3 single-head self-attention."""

import ast
import inspect
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.attention import SingleHeadSelfAttention
from tinyllm.embeddings import EmbeddingLayer


def assert_matrix_close(actual, expected, tolerance=1e-12):
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected):
        assert len(actual_row) == len(expected_row)
        for actual_value, expected_value in zip(actual_row, expected_row):
            assert actual_value == pytest.approx(expected_value, abs=tolerance)


def manual_projection(embeddings, weights):
    return [
        [
            sum(
                row[input_index] * weights[input_index][output_index]
                for input_index in range(len(row))
            )
            for output_index in range(len(weights[0]))
        ]
        for row in embeddings
    ]


def test_properties_are_read_only_and_weight_tables_have_rectangular_shapes():
    attention = SingleHeadSelfAttention(3, 2, 4, seed=21)

    assert (attention.input_dim, attention.key_dim, attention.value_dim) == (3, 2, 4)
    assert type(attention.get_query_weights()) is list
    assert type(attention.get_key_weights()) is list
    assert type(attention.get_value_weights()) is list
    assert len(attention.get_query_weights()) == 3
    assert len(attention.get_key_weights()) == 3
    assert len(attention.get_value_weights()) == 3
    assert all(len(row) == 2 for row in attention.get_query_weights())
    assert all(len(row) == 2 for row in attention.get_key_weights())
    assert all(len(row) == 4 for row in attention.get_value_weights())
    assert all(
        type(value) is float
        for table in (
            attention.get_query_weights(),
            attention.get_key_weights(),
            attention.get_value_weights(),
        )
        for row in table
        for value in row
    )

    for property_name in ("input_dim", "key_dim", "value_dim"):
        with pytest.raises(AttributeError):
            setattr(attention, property_name, 99)


def test_seeded_weights_use_local_generator_and_documented_fill_order():
    seed = 22
    attention = SingleHeadSelfAttention(2, 3, 2, seed=seed)
    generator = random.Random(seed)
    expected_query = [
        [generator.uniform(-0.02, 0.02) for _ in range(3)] for _ in range(2)
    ]
    expected_key = [
        [generator.uniform(-0.02, 0.02) for _ in range(3)] for _ in range(2)
    ]
    expected_value = [
        [generator.uniform(-0.02, 0.02) for _ in range(2)] for _ in range(2)
    ]

    assert attention.get_query_weights() == expected_query
    assert attention.get_key_weights() == expected_key
    assert attention.get_value_weights() == expected_value
    assert all(
        -0.02 <= value <= 0.02
        for table in (expected_query, expected_key, expected_value)
        for row in table
        for value in row
    )


def test_project_matches_bias_free_formula_for_rectangular_dimensions():
    embeddings = [
        [1.0, -2.0, 0.5],
        [-0.25, 2.0, 1.5],
        [3.0, 0.0, -1.0],
    ]
    attention = SingleHeadSelfAttention(3, 2, 4, seed=23)
    query_weights = attention.get_query_weights()
    key_weights = attention.get_key_weights()
    value_weights = attention.get_value_weights()

    query, key, value = attention.project(embeddings)

    assert_matrix_close(query, manual_projection(embeddings, query_weights))
    assert_matrix_close(key, manual_projection(embeddings, key_weights))
    assert_matrix_close(value, manual_projection(embeddings, value_weights))
    assert all(len(row) == 2 for row in query)
    assert all(len(row) == 2 for row in key)
    assert all(len(row) == 4 for row in value)


def test_scores_match_scaled_all_to_all_formula_including_future_keys():
    embeddings = [[0.5, -1.0], [2.0, 0.25], [-1.5, 3.0]]
    attention = SingleHeadSelfAttention(2, 3, 2, seed=24)
    query, key, _ = attention.project(embeddings)
    expected = [
        [
            sum(
                query[i][dimension] * key[j][dimension]
                for dimension in range(attention.key_dim)
            )
            / math.sqrt(attention.key_dim)
            for j in range(len(embeddings))
        ]
        for i in range(len(embeddings))
    ]

    scores = attention.compute_scores(embeddings)

    assert_matrix_close(scores, expected)
    assert len(scores) == 3
    assert all(len(row) == 3 for row in scores)
    assert scores[0][2] == pytest.approx(expected[0][2])


def test_attention_weights_preserve_expected_future_column_from_scores():
    embeddings = [[0.5, -1.0], [2.0, 0.25], [-1.5, 3.0]]
    attention = SingleHeadSelfAttention(2, 3, 2, seed=24)
    scores = attention.compute_scores(embeddings)
    expected_weights = []
    for score_row in scores:
        maximum = max(score_row)
        exponentials = [math.exp(score - maximum) for score in score_row]
        denominator = sum(exponentials)
        expected_weights.append(
            [exponential / denominator for exponential in exponentials]
        )

    weights = attention.compute_attention_weights(embeddings)

    assert_matrix_close(weights, expected_weights)
    assert expected_weights[0][2] > 0.0
    assert weights[0][2] > 0.0


def test_causal_api_is_keyword_only_and_defaults_to_unmasked_behavior():
    attention = SingleHeadSelfAttention(2, 3, 2, seed=24)
    embeddings = [[0.5, -1.0], [2.0, 0.25], [-1.5, 3.0]]

    for method_name in ("compute_attention_weights", "forward"):
        parameters = inspect.signature(
            getattr(SingleHeadSelfAttention, method_name)
        ).parameters
        assert tuple(parameters) == ("self", "embeddings", "causal")
        assert parameters["causal"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["causal"].default is False

        method = getattr(attention, method_name)
        assert method(embeddings) == method(embeddings, causal=False)
        with pytest.raises(TypeError):
            method(embeddings, True)

    for method_name in ("project", "compute_scores"):
        parameters = inspect.signature(
            getattr(SingleHeadSelfAttention, method_name)
        ).parameters
        assert tuple(parameters) == ("self", "embeddings")
        with pytest.raises(TypeError):
            getattr(attention, method_name)(embeddings, causal=True)


def test_empty_input_supports_causal_and_unmasked_modes():
    attention = SingleHeadSelfAttention(3, 2, 4)

    assert attention.compute_attention_weights([]) == []
    assert attention.forward([]) == []
    for causal in (False, True):
        assert attention.compute_attention_weights([], causal=causal) == []
        assert attention.forward([], causal=causal) == []


def test_single_token_causal_attention_is_identity():
    embeddings = [[0.25, -1.5, 2.0]]
    attention = SingleHeadSelfAttention(3, 2, 4, seed=26)
    _, _, values = attention.project(embeddings)

    assert attention.compute_attention_weights(embeddings, causal=True) == [[1.0]]
    assert attention.forward(embeddings, causal=True) == values


def test_causal_attention_is_lower_triangular_with_exact_future_zeros():
    embeddings = [
        [0.5, -1.0],
        [2.0, 0.25],
        [-1.5, 3.0],
        [0.0, 1.25],
    ]
    attention = SingleHeadSelfAttention(2, 3, 4, seed=24)

    weights = attention.compute_attention_weights(embeddings, causal=True)

    assert len(weights) == len(embeddings)
    assert all(len(row) == len(embeddings) for row in weights)
    for query_index, row in enumerate(weights):
        assert all(math.isfinite(value) and value >= 0.0 for value in row)
        assert sum(row) == pytest.approx(1.0)
        assert row[query_index] > 0.0
        assert row[query_index + 1 :] == [0.0] * (len(embeddings) - query_index - 1)


def test_causal_weights_match_prefix_softmax_of_unmasked_scores():
    embeddings = [[0.5, -1.0], [2.0, 0.25], [-1.5, 3.0]]
    attention = SingleHeadSelfAttention(2, 3, 2, seed=24)
    scores = attention.compute_scores(embeddings)
    causal_weights = attention.compute_attention_weights(embeddings, causal=True)
    unmasked_weights = attention.compute_attention_weights(embeddings)

    expected_weights = []
    for query_index, score_row in enumerate(scores):
        allowed_scores = score_row[: query_index + 1]
        maximum = max(allowed_scores)
        exponentials = [math.exp(score - maximum) for score in allowed_scores]
        denominator = sum(exponentials)
        expected_weights.append(
            [
                *(exponential / denominator for exponential in exponentials),
                *([0.0] * (len(score_row) - query_index - 1)),
            ]
        )

    assert_matrix_close(causal_weights, expected_weights)
    assert unmasked_weights[0][2] > 0.0
    assert causal_weights[0][0] > unmasked_weights[0][0]


def test_causal_mode_validates_full_unmasked_score_matrix_before_exclusion():
    attention = SingleHeadSelfAttention(1, 1, 1, seed=30)

    with pytest.raises(ValueError, match="non-finite score arithmetic"):
        attention.compute_attention_weights(
            [[1.0], [sys.float_info.max]],
            causal=True,
        )


def test_causal_softmax_handles_extreme_finite_inputs():
    embeddings = [
        [1000.0, -1000.0],
        [-1000.0, 1000.0],
        [1000.0, -1000.0],
    ]
    attention = SingleHeadSelfAttention(2, 2, 3, seed=25)

    weights = attention.compute_attention_weights(embeddings, causal=True)

    assert all(
        math.isfinite(value) and value >= 0.0 for row in weights for value in row
    )
    for row in weights:
        assert sum(row) == pytest.approx(1.0)


def test_causal_forward_matches_weighted_sum_of_projected_values():
    embeddings = [
        [0.25, -1.5, 2.0],
        [1.0, 0.5, -0.75],
        [-2.0, 1.25, 0.5],
    ]
    attention = SingleHeadSelfAttention(3, 2, 4, seed=26)
    weights = attention.compute_attention_weights(embeddings, causal=True)
    _, _, values = attention.project(embeddings)
    expected = [
        [
            sum(
                weights[query_index][key_index] * values[key_index][dimension]
                for key_index in range(query_index + 1)
            )
            for dimension in range(attention.value_dim)
        ]
        for query_index in range(len(embeddings))
    ]

    result = attention.forward(embeddings, causal=True)

    assert_matrix_close(result, expected)
    assert all(len(row) == 4 for row in result)


@pytest.mark.parametrize("causal", [0, 1, None, "true", 1.0])
@pytest.mark.parametrize("method_name", ["compute_attention_weights", "forward"])
def test_non_boolean_causal_values_raise_type_error(method_name, causal):
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(TypeError):
        getattr(attention, method_name)([], causal=causal)


@pytest.mark.parametrize("method_name", ["compute_attention_weights", "forward"])
@pytest.mark.parametrize(
    "embeddings, expected_exception",
    [
        (None, TypeError),
        ([[1.0]], ValueError),
        ([[math.inf, 0.0]], ValueError),
    ],
)
def test_causal_mode_retains_phase_three_input_validation(
    method_name,
    embeddings,
    expected_exception,
):
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(expected_exception):
        getattr(attention, method_name)(embeddings, causal=True)


def test_causal_mode_is_deterministic_and_does_not_touch_global_random_state():
    original_state = random.getstate()
    try:
        random.seed(33)
        state_before = random.getstate()
        embeddings = [[0.5, -1.0], [2.0, 0.25], [-1.5, 3.0]]
        first_attention = SingleHeadSelfAttention(2, 3, 2, seed=34)
        first_weights = first_attention.compute_attention_weights(
            embeddings,
            causal=True,
        )
        first_output = first_attention.forward(embeddings, causal=True)
        state_after = random.getstate()

        random.seed(999)
        second_attention = SingleHeadSelfAttention(2, 3, 2, seed=34)
        second_weights = second_attention.compute_attention_weights(
            embeddings,
            causal=True,
        )
        second_output = second_attention.forward(embeddings, causal=True)

        assert state_after == state_before
        assert first_weights == second_weights
        assert first_output == second_output
    finally:
        random.setstate(original_state)


def test_causal_results_and_inputs_are_defensive_copies():
    embeddings = [[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]]
    original_embeddings = [row.copy() for row in embeddings]
    attention = SingleHeadSelfAttention(2, 2, 2, seed=35)

    weights = attention.compute_attention_weights(embeddings, causal=True)
    expected_weights = [row.copy() for row in weights]
    output = attention.forward(embeddings, causal=True)
    expected_output = [row.copy() for row in output]

    weights[0][0] += 100.0
    output[0][0] += 100.0

    assert embeddings == original_embeddings
    assert attention.compute_attention_weights(embeddings, causal=True) == (
        expected_weights
    )
    assert attention.forward(embeddings, causal=True) == expected_output


def test_empty_input_is_valid_for_every_calculation_method():
    attention = SingleHeadSelfAttention(3, 2, 4)

    assert attention.project([]) == ([], [], [])
    assert attention.compute_scores([]) == []
    assert attention.compute_attention_weights([]) == []
    assert attention.forward([]) == []


def test_stable_softmax_handles_extreme_finite_inputs():
    embeddings = [
        [1000.0, -1000.0],
        [-1000.0, 1000.0],
        [1000.0, -1000.0],
    ]
    attention = SingleHeadSelfAttention(2, 2, 3, seed=25)

    weights = attention.compute_attention_weights(embeddings)

    assert all(
        math.isfinite(value) and value >= 0.0 for row in weights for value in row
    )
    for row in weights:
        assert sum(row) == pytest.approx(1.0)


def test_forward_matches_weighted_sum_of_projected_values():
    embeddings = [[0.25, -1.5, 2.0], [1.0, 0.5, -0.75]]
    attention = SingleHeadSelfAttention(3, 2, 4, seed=26)
    weights = attention.compute_attention_weights(embeddings)
    _, _, values = attention.project(embeddings)
    expected = [
        [
            sum(
                weights[query_index][key_index] * values[key_index][dimension]
                for key_index in range(len(embeddings))
            )
            for dimension in range(attention.value_dim)
        ]
        for query_index in range(len(embeddings))
    ]

    result = attention.forward(embeddings)

    assert_matrix_close(result, expected)
    assert all(len(row) == 4 for row in result)


def test_input_and_observable_results_are_defensive_copies():
    embeddings = [[1.0, 2.0], [3.0, 4.0]]
    original_embeddings = [row.copy() for row in embeddings]
    attention = SingleHeadSelfAttention(2, 2, 2, seed=27)

    query, key, value = attention.project(embeddings)
    query[0][0] += 100.0
    key[0][0] += 100.0
    value[0][0] += 100.0
    query_weights = attention.get_query_weights()
    key_weights = attention.get_key_weights()
    value_weights = attention.get_value_weights()
    query_weights[0][0] += 100.0
    key_weights[0][0] += 100.0
    value_weights[0][0] += 100.0

    assert embeddings == original_embeddings
    assert attention.project(embeddings) != (query, key, value)
    assert attention.get_query_weights()[0][0] != query_weights[0][0]
    assert attention.get_key_weights()[0][0] != key_weights[0][0]
    assert attention.get_value_weights()[0][0] != value_weights[0][0]


@pytest.mark.parametrize(
    "method_name",
    ["compute_scores", "compute_attention_weights", "forward"],
)
def test_calculation_results_are_isolated_from_mutation(method_name):
    embeddings = [[1.0, 2.0], [3.0, 4.0]]
    attention = SingleHeadSelfAttention(2, 2, 2, seed=27)
    calculate = getattr(attention, method_name)

    first_result = calculate(embeddings)
    expected_result = [row.copy() for row in first_result]
    first_result[0][0] += 100.0

    assert calculate(embeddings) == expected_result


def test_phase_two_embeddings_pass_directly_to_forward():
    embedding_layer = EmbeddingLayer(
        vocab_size=5,
        embedding_dim=3,
        max_context_length=4,
        seed=28,
    )
    embeddings = embedding_layer.embed([1, 3, 0])
    attention = SingleHeadSelfAttention(3, 2, 4, seed=29)

    result = attention.forward(embeddings)

    assert len(result) == 3
    assert all(len(row) == 4 for row in result)
    assert all(type(value) is float for row in result for value in row)


@pytest.mark.parametrize(
    "configuration",
    [
        {"input_dim": True},
        {"key_dim": False},
        {"value_dim": 1.5},
        {"seed": "1"},
    ],
)
def test_invalid_configuration_types_raise_type_error(configuration):
    values = {"input_dim": 2, "key_dim": 3, "value_dim": 4, "seed": 0}
    values.update(configuration)

    with pytest.raises(TypeError):
        SingleHeadSelfAttention(**values)


@pytest.mark.parametrize(
    "configuration",
    [
        {"input_dim": 0},
        {"key_dim": -1},
        {"value_dim": 0},
        {"seed": -1},
    ],
)
def test_invalid_configuration_values_raise_value_error(configuration):
    values = {"input_dim": 2, "key_dim": 3, "value_dim": 4, "seed": 0}
    values.update(configuration)

    with pytest.raises(ValueError):
        SingleHeadSelfAttention(**values)


@pytest.mark.parametrize(
    "embeddings",
    [
        None,
        1.0,
        "text",
        b"text",
        bytearray(b"text"),
        {"row": [1.0, 2.0]},
        {1.0, 2.0},
    ],
)
def test_invalid_outer_containers_raise_type_error(embeddings):
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(TypeError):
        attention.forward(embeddings)


def test_generator_outer_container_is_rejected():
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(TypeError):
        attention.forward((row for row in [[1.0, 2.0]]))


@pytest.mark.parametrize(
    "row",
    [
        "text",
        b"text",
        bytearray(b"text"),
        {1.0, 2.0},
        1.0,
    ],
)
def test_invalid_row_containers_raise_type_error(row):
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(TypeError):
        attention.forward([row])


def test_generator_row_is_rejected():
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(TypeError):
        attention.forward([(value for value in [1.0, 2.0])])


@pytest.mark.parametrize("row", [[], [1.0], [1.0, 2.0, 3.0]])
def test_wrong_row_width_raises_value_error(row):
    attention = SingleHeadSelfAttention(2, 2, 2)

    with pytest.raises(ValueError):
        attention.forward([row])


@pytest.mark.parametrize("value", [True, False, "1.0", None, 1 + 2j])
def test_invalid_cell_types_raise_type_error(value):
    attention = SingleHeadSelfAttention(1, 2, 2)

    with pytest.raises(TypeError):
        attention.forward([[value]])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**400])
def test_non_finite_cell_values_raise_value_error(value):
    attention = SingleHeadSelfAttention(1, 2, 2)

    with pytest.raises(ValueError):
        attention.forward([[value]])


def test_arithmetic_overflow_raises_value_error():
    attention = SingleHeadSelfAttention(1, 1, 1, seed=30)

    with pytest.raises(ValueError):
        attention.compute_scores([[sys.float_info.max]])


def test_same_seed_is_deterministic_and_does_not_touch_global_random_state():
    original_state = random.getstate()
    try:
        random.seed(31)
        state_before = random.getstate()
        first = SingleHeadSelfAttention(2, 3, 2, seed=32)
        state_after = random.getstate()

        random.seed(999)
        second = SingleHeadSelfAttention(2, 3, 2, seed=32)

        assert state_after == state_before
        assert first.get_query_weights() == second.get_query_weights()
        assert first.get_key_weights() == second.get_key_weights()
        assert first.get_value_weights() == second.get_value_weights()
        embeddings = [[0.5, -1.0], [2.0, 0.25]]
        assert first.forward(embeddings) == second.forward(embeddings)
    finally:
        random.setstate(original_state)


def test_attention_module_has_only_standard_library_runtime_imports():
    module_path = Path("src/tinyllm/attention.py")
    module_source = (Path(__file__).parent.parent / module_path).read_text()
    module = ast.parse(module_source)
    imported_roots = set()

    for node in module.body:
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots <= {"collections", "math", "numbers", "random"}
