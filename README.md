# TinyLLM

TinyLLM is a small decoder-only language model project built from scratch for
learning. It favors clear implementations, observable intermediate results,
and tests over production performance. The learning plan is documented in the
[TinyLLM roadmap](building-a-tiny-educational-llm.md).

## Current scope

The documented learner-facing implementation currently includes:

- A character tokenizer that maps Unicode code points to token IDs.
- A deterministic Byte Pair Encoding (BPE) tokenizer with inspectable merge
  rules and encoding traces.
- Standard-library command-line examples for inspecting vocabularies and
  comparing character and BPE tokenization.
- Phase 2 `EmbeddingLayer`, which combines token lookup vectors with learned
  absolute positional vectors using an element-wise sum. The tables are
  seeded and inspectable; Phase 2 does not provide parameter updates or
  training.
- Phase 3's current single-head, unmasked self-attention implementation in
  `src/tinyllm/attention.py`. Phase 3 remains the active project phase and is
  still unverified.

## Repository layout

```text
src/tinyllm/
  tokenizer/              Character and BPE tokenizer implementations
  embeddings.py           Token and learned absolute positional embeddings
  attention.py            Current single-head, unmasked self-attention
examples/
  observe_vocab.py        Vocabulary inspection and BPE trace demo
  compare_tokenizers.py   Character-versus-BPE comparison demo
  observe_attention.py    Demonstration of the current Phase 3 attention
tests/                    pytest test suite and corpus fixture
docs/spec.md              Requirements, design decisions, and project state
building-a-tiny-educational-llm.md
                           Learning roadmap
```

## Setup and validation

Prerequisites:

- Python 3.10 or newer.
- `pytest` for the test suite. The runtime implementation uses the Python
  standard library only.

From the repository root, a virtual environment is optional but recommended:

```text
python -m venv .venv
```

Activate `.venv` using the command appropriate for your shell, then install
the development test dependency:

```text
python -m pip install pytest
```

The recorded build and test commands are:

```text
python -m compileall -q src/tinyllm
python -m pytest tests/ -v
```

These commands are documented checks; run them from the repository root when
you want to validate the current checkout.

## Examples

The example scripts configure the `src/` layout themselves, so they can be run
directly from the repository root:

```text
python examples/compare_tokenizers.py --text "the quick brown fox jumps over the lazy dog."
python examples/compare_tokenizers.py --corpus tests/fixtures/sample_corpus.txt --bpe-vocab-size 256
python examples/observe_vocab.py char --text "Hello, world!"
python examples/observe_vocab.py bpe --bpe-vocab-size 100 --text "Hello, world!"
```

`observe_vocab.py` can also export the inspected vocabulary with
`--export-json path/to/vocab.json`.

The attention observation script demonstrates the current Phase 3 single-head,
unmasked self-attention implementation. Phase 3 remains active but unverified:

```text
python examples/observe_attention.py
```

## Python API

The tokenizer package exports `Tokenizer`, `CharacterTokenizer`, and
`BPETokenizer`. `EmbeddingLayer` is imported from `tinyllm.embeddings`. With
the repository's `src/` layout, set `PYTHONPATH=src` before running this
snippet (in PowerShell: `$env:PYTHONPATH = "src"`).

```python
from tinyllm.embeddings import EmbeddingLayer
from tinyllm.tokenizer import CharacterTokenizer

corpus = "hello world"
tokenizer = CharacterTokenizer(corpus)
token_ids = tokenizer.encode("hello")

print(token_ids)
print(tokenizer.decode(token_ids))

layer = EmbeddingLayer(
    vocab_size=tokenizer.get_vocab_size(),
    embedding_dim=8,
    max_context_length=len(token_ids),
    seed=7,
)
vectors = layer.embed(token_ids)
print(len(vectors), len(vectors[0]))
```

## Design choices

The choices recorded in [docs/spec.md](docs/spec.md) include:

- Tokenizers operate on Unicode code points, using Python `str` characters,
  rather than UTF-8 bytes.
- ID `0` is reserved for `<UNK>`. Unknown input characters encode to that ID,
  and decoding it produces the literal string `<UNK>`.
- Decoding an invalid token ID raises `ValueError` instead of silently
  repairing the input.
- Runtime implementation code uses the Python standard library. Nested Python
  lists are the intentional matrix representation for the embedding layer.
- Tests use pytest.

## Status and roadmap

Phase 3 is the active project phase. Its current single-head, unmasked
self-attention implementation lives in `src/tinyllm/attention.py`, and
`examples/observe_attention.py` demonstrates it. Phase 3 remains unverified.
Causal masking, transformer blocks, training and backpropagation, text
generation, and a KV cache remain deferred to later phases. See the
[roadmap](building-a-tiny-educational-llm.md) for the planned phase order and
[docs/spec.md](docs/spec.md) for the recorded project state.