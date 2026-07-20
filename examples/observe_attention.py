"""Observe a single attention head with a readable text matrix."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.attention import SingleHeadSelfAttention
from tinyllm.embeddings import EmbeddingLayer


def print_attention_matrix(title: str, weights: list[list[float]]) -> None:
    print(title)
    print("          " + " ".join(f"key {index:>5}" for index in range(len(weights))))
    for query_index, row in enumerate(weights):
        values = " ".join(f"{value:8.4f}" for value in row)
        print(f"query {query_index:>2} | {values}")


def main() -> None:
    token_ids = [1, 3, 2, 1]
    embedding_layer = EmbeddingLayer(
        vocab_size=6,
        embedding_dim=4,
        max_context_length=4,
        seed=41,
    )
    embeddings = embedding_layer.embed(token_ids)
    attention = SingleHeadSelfAttention(
        input_dim=embedding_layer.embedding_dim,
        key_dim=3,
        value_dim=2,
        seed=42,
    )
    unmasked_weights = attention.compute_attention_weights(embeddings)
    causal_weights = attention.compute_attention_weights(embeddings, causal=True)
    causal_output = attention.forward(embeddings, causal=True)

    print(f"Token sequence: {token_ids}")
    print_attention_matrix(
        "Unmasked attention weights (all query-key pairs):",
        unmasked_weights,
    )
    print_attention_matrix(
        "Causal attention weights (causal=True; future keys are zero):",
        causal_weights,
    )
    print(f"Causal forward output shape: ({len(causal_output)}, {attention.value_dim})")


if __name__ == "__main__":
    main()
