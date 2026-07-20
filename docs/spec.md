# Project Spec

> Single source of truth for the SDLC workflow. Agents read and update this file as work progresses.

## Current State

`DONE`

<!-- One of: GATHERING_REQS | DESIGN | PLANNING | CODING | REVIEW | TESTING | DEPLOYMENT_READINESS | DONE -->

## Review Cycle

`0`

<!-- Hard cap: 3. Incremented by the Supervisor each time Reviewer requests changes. Reset to 0 on approval. At 3, escalate to the user instead of looping again. -->

---

## Goal

Build a tiny educational decoder-only LLM from scratch on a desktop, using
`building-a-tiny-educational-llm.md` as the learning roadmap. The project should
prioritize clarity, observability, and testability over production performance;
it is not intended to become a useful production model.

**Phase 1 (Tokenizer) is complete and retained below as historical context.**
This specification now defines Phase 2 (Embeddings) as the active implementation
scope. Subsequent phases such as attention and training remain deferred.

## Requirements

### R1 — Character-level tokenizer

1. **R1.1 — Encoding:** Convert any input text (string) into a sequence of
   integer token IDs where each unique character maps to a unique token ID.
2. **R1.2 — Decoding:** Convert a sequence of token IDs back into the original
   text (string) using the reverse character-to-token mapping.
3. **R1.3 — Vocabulary construction:** Build the character vocabulary from a
   provided corpus or a fixed set of characters. The vocabulary must be
   deterministic (repeated runs on the same input produce identical results).
4. **R1.4 — Unknown character handling:** Define and implement deterministic
   behavior when encoding encounters a character not in the vocabulary (e.g.,
   map to a special `<UNK>` token or reject with a clear error).
5. **R1.5 — Round-trip correctness:** For all text in the vocabulary, encoding
   followed by decoding must reproduce the original text exactly (modulo any
   defined behavior for unknown characters).
6. **R1.6 — Educational observability:** Provide functionality to inspect the
   character vocabulary, view the character-to-token-ID mapping, and observe the
   token sequence produced by encoding a sample string.

### R2 — Byte Pair Encoding (BPE) tokenizer

1. **R2.1 — Vocabulary construction from corpus:** Build a BPE vocabulary from a
   text corpus by iteratively merging the most frequent adjacent token pairs
   until a target vocabulary size is reached. The merge order must be
   deterministic and reproducible when given the same corpus and vocabulary size.
2. **R2.2 — Encoding:** Convert input text into a sequence of BPE token IDs
   using the learned merge rules. The encoding process must apply merge rules in
   the correct precedence order (merge rules learned earlier take priority).
3. **R2.3 — Decoding:** Convert a sequence of BPE token IDs back into the
   original text. Decoding must correctly reconstruct multi-character tokens.
4. **R2.4 — Base character handling:** The BPE vocabulary must include all
   individual characters (or bytes) from the training corpus as initial tokens so
   that any input character can be encoded even if no learned merges apply.
5. **R2.5 — Unknown token handling:** When encoding text that contains
   characters not seen during vocabulary construction, the tokenizer must fall
   back to a deterministic strategy (e.g., encode at the character level, map to
   `<UNK>`, or reject with a clear error message).
6. **R2.6 — Round-trip correctness:** For any text encodable with the learned
   vocabulary, encoding followed by decoding must reproduce the original text
   exactly (modulo defined unknown-character behavior).
7. **R2.7 — Deterministic merge operations:** The merge selection during
   vocabulary training must break ties deterministically (e.g., lexicographic
   order) to ensure reproducibility.
8. **R2.8 — Educational observability:** Provide functionality to:
   - Inspect the final BPE vocabulary (list of tokens and their IDs).
   - View the learned merge rules in the order they were applied.
   - Trace the encoding process for a sample string, showing which merges were
     applied at each step.
   - Compare vocabulary size, average tokens-per-character, and sequence length
     for character-level vs. BPE tokenization on the same text.

### R3 — Edge and error cases (both tokenizers)

1. **R3.1 — Empty input:** Both tokenizers must handle empty strings gracefully
   (e.g., return an empty token sequence and successfully decode back to an
   empty string).
2. **R3.2 — Whitespace preservation:** Both tokenizers must preserve whitespace
   characters (spaces, tabs, newlines) in round-trip encoding/decoding.
3. **R3.3 — Unicode support:** The Architect will specify the expected Unicode
   handling strategy (e.g., UTF-8 bytes, Unicode code points, restricted ASCII).
   The implementation must document and test the chosen strategy.
4. **R3.4 — Large inputs:** Both tokenizers should process reasonably large
   inputs (at least 1 MB of text) without crashes or excessive memory usage;
   performance characteristics should be documented for educational purposes.
5. **R3.5 — Invalid token IDs during decoding:** When decoding, if a token ID
   outside the valid vocabulary range is encountered, the tokenizer must either
   raise a clear error or map to a defined placeholder (e.g., `<UNK>`), and this
   behavior must be documented.

### R4 — Implementation language and framework

The Architect will select the implementation language, framework, file structure,
and test command. The PM defers this decision to the Architect phase. The
requirements above are language-agnostic and must be satisfied regardless of the
selected stack.

## Acceptance Criteria

### Character-level tokenizer

- [x] Encodes a sample string (e.g., "Hello, world!") into a sequence of integer
      token IDs and decodes it back to the original string with no data loss.
- [x] Encodes and decodes an empty string correctly.
- [x] Encodes and decodes a string containing whitespace (spaces, tabs,
      newlines) correctly.
- [x] Documents and demonstrates the chosen unknown-character handling strategy
      (error or `<UNK>` token).
- [x] Provides a function or method to display the character vocabulary and
      character-to-token-ID mapping.
- [x] Passes deterministic round-trip tests: for a set of known strings,
      `decode(encode(text)) == text` for all characters in the vocabulary.

### BPE tokenizer

- [x] Constructs a BPE vocabulary from a small sample corpus (e.g., 10 KB text
      file) with a target vocabulary size (e.g., 256 tokens) and completes in
      reasonable time (seconds to minutes on a desktop).
- [x] Repeated vocabulary construction runs on the same corpus and vocabulary
      size produce identical merge rules and token IDs (determinism test).
- [x] Encodes a sample string using the learned BPE vocabulary and decodes it
      back to the original string with no data loss.
- [x] Encodes and decodes an empty string correctly.
- [x] Encodes and decodes a string containing whitespace (spaces, tabs,
      newlines) correctly.
- [x] Successfully encodes text containing characters not in the training corpus,
      using the documented fallback strategy (base characters or `<UNK>`).
- [x] Provides functionality to display:
  - The final BPE vocabulary (all tokens and their IDs).
  - The learned merge rules in the order applied.
  - A step-by-step trace of encoding a sample string, showing which merges were
    applied.
- [x] Demonstrates that BPE produces shorter token sequences than character-level
      tokenization on typical natural language text (e.g., compute and display
      average tokens-per-character for a test paragraph).
- [x] Passes deterministic round-trip tests: for a set of known strings,
      `decode(encode(text)) == text` for all text within the vocabulary's
      coverage.
- [x] Documents the merge tie-breaking rule and verifies it with a test case
      where two pairs have identical frequency.

### Educational observability

- [x] Produces clear output showing the character vocabulary for the
      character-level tokenizer.
- [x] Produces clear output showing the BPE vocabulary, merge rules, and a
      sample encoding trace for the BPE tokenizer.
- [x] Includes a comparison script or notebook that tokenizes the same text with
      both tokenizers and reports:
  - Vocabulary size.
  - Token sequence length.
  - Average tokens-per-character.

### Testing and validation

- [x] All deterministic behaviors (vocabulary construction, encoding, decoding,
      unknown-character handling) are covered by automated tests.
- [x] Round-trip correctness is validated for both tokenizers with at least 10
      diverse test strings (including edge cases: empty, whitespace-only,
      Unicode if supported, long input).
- [x] Edge and error cases (R3.1–R3.5) are tested and documented.

## Out of Scope

_(Explicit non-goals for Phase 1.)_

- Model architecture, embeddings, attention, or training logic (deferred to
  future phases).
- Subword tokenization algorithms other than BPE (e.g., WordPiece, Unigram,
  SentencePiece) unless the Architect explicitly chooses one of these instead of
  BPE.
- Production-quality tokenization performance (streaming, parallelization,
  memory optimization).
- Tokenizer serialization/deserialization to disk (deferred unless the Architect
  identifies it as necessary for Phase 1).
- Integration with external tokenizer libraries (the goal is to implement from
  scratch for educational purposes, not wrap existing tools).
- Graphical UI or web interface for tokenization (command-line or programmatic
  API is sufficient).

---

## Design

_(Designer — frontend/UI projects only. Screens & flows, screen states (empty/loading/error/success), layout & components, design tokens, accessibility target. Skip for non-UI projects.)_

---

## Tech Stack

**Language:** Python 3.10+

**Core Implementation:** Standard library only (no external tokenizer libraries)
- `collections.Counter` — frequency counting for BPE merge selection
- `random.Random` — local seeded initialization for Phase 2 embedding tables
- `typing` — type hints for educational clarity
- `pathlib` — file I/O
- `json` — vocabulary inspection output format

**Testing:** pytest 8.x
- `pytest-cov` — coverage reporting (dev dependency)

**Build Command:** `python -m compileall -q src/tinyllm`

**Test Command:** `pytest tests/ -v`

**Rationale:**
- Python offers maximum clarity for educational code.
- Standard library implementation teaches fundamentals without abstraction layers.
- pytest provides excellent failure diagnostics for learning.
- Simple structure allows focus on tokenization algorithms, not tooling.

### Policy Decisions

**Unicode Handling (R3.3):** Unicode code points (Python `str` default).
- Each character is a Unicode code point; BPE operates on characters, not UTF-8 bytes.
- Simpler for educational purposes; byte-level can be explored later.
- Full Unicode range supported (emojis, CJK, etc.).

**Unknown Character Behavior (R1.4, R2.5):** Map to `<UNK>` token (ID=0).
- Both tokenizers reserve ID 0 for unknown characters.
- Encoding never fails; unknown chars become `<UNK>`.
- Decoding `<UNK>` produces the literal string `"<UNK>"`.
- Deterministic and testable.

**Invalid Token ID Behavior (R3.5):** Raise `ValueError` with clear message.
- Example: `ValueError: Token ID 9999 is outside valid range [0, 255]`.
- Fail-fast for educational visibility; production systems might use `<UNK>`.

**BPE Tie-breaking (R2.7):** Lexicographic order on character/token-string pair tuple.
- When two pairs have identical frequency, choose `min((token_a, token_b))`.
- Deterministic across Python versions and platforms.

**Target Vocabulary Size (R2.1):** Must be ≥ base vocabulary size.
- BPE training requires `target_vocab_size >= len(base_characters)`.
- If `target_vocab_size < base_size`, raise `ValueError` before training starts.
- Prevents impossible merge scenarios.

**Large Input Handling (R3.4):** Tested up to 1 MB; performance documented.
- BPE training is O(n·m·k) where n=corpus size, m=merges, k=average token length.
- Acceptable for educational use; optimizations deferred.

---

## File Structure

```
src/tinyllm/__init__.py
src/tinyllm/tokenizer/__init__.py
src/tinyllm/tokenizer/base.py
src/tinyllm/tokenizer/vocab.py
src/tinyllm/tokenizer/character.py
src/tinyllm/tokenizer/bpe.py
src/tinyllm/embeddings.py
tests/
tests/test_character.py
tests/test_bpe.py
tests/test_edge_cases.py
tests/test_round_trip.py
tests/test_embeddings.py
tests/fixtures/sample_corpus.txt
examples/compare_tokenizers.py
examples/observe_vocab.py
.github/sdlc-config.yml
scripts/scope-audit.ps1
docs/spec.md
```

**Description:**
- `src/tinyllm/tokenizer/base.py` — Abstract base class defining the tokenizer interface (encode, decode, vocab methods).
- `src/tinyllm/tokenizer/character.py` — Character-level tokenizer implementation (R1.x).
- `src/tinyllm/tokenizer/bpe.py` — BPE tokenizer implementation (R2.x).
- `src/tinyllm/tokenizer/vocab.py` — Shared vocabulary utilities (ID mapping, `<UNK>` handling).
- `src/tinyllm/embeddings.py` — Phase 2 token and absolute positional embedding tables,
  validation, inspection, and combined lookup (R5.x).
- `tests/test_character.py` — Character tokenizer unit tests.
- `tests/test_bpe.py` — BPE tokenizer unit tests (determinism, merging, encoding/decoding).
- `tests/test_edge_cases.py` — Tests for R3.1–R3.5 (empty strings, whitespace, Unicode, large inputs, invalid IDs).
- `tests/test_round_trip.py` — Round-trip correctness tests for both tokenizers.
- `tests/test_embeddings.py` — Phase 2 embedding table, lookup, validation, determinism,
  representation, and combination tests (R5.1–R5.7).
- `tests/fixtures/sample_corpus.txt` — Small (10 KB) text corpus for BPE training tests.
- `examples/compare_tokenizers.py` — CLI script comparing character vs. BPE tokenization (AC: Educational observability).
- `examples/observe_vocab.py` — CLI script to inspect vocabulary and trace encoding steps (R1.6, R2.8).
- `.github/sdlc-config.yml` — authoritative stack, testing, and workflow configuration.
- `scripts/scope-audit.ps1` — Phase 2 scope and drift audit workflow gate.
- `docs/spec.md` — SDLC state, Phase 2 requirements, implementation plan, review findings, and test results.

---

## Implementation Plan

### 1. Base Tokenizer Interface
**File:** `src/tinyllm/tokenizer/base.py`  
**Requirements:** R1 (interface), R2 (interface)  
**Description:** Abstract base class with `encode(text: str) -> list[int]`, `decode(tokens: list[int]) -> str`, and vocabulary inspection methods. Documents the contract both tokenizers must satisfy.
- [x] Complete

### 2. Vocabulary Utilities
**File:** `src/tinyllm/tokenizer/vocab.py`  
**Requirements:** R1.3, R1.4, R2.4, R2.5, R3.5  
**Description:** Helper functions for building deterministic vocabularies, managing `<UNK>` token (ID=0), mapping characters↔IDs, and validating token IDs during decode.
- [x] Complete

### 3. Character-Level Tokenizer
**File:** `src/tinyllm/tokenizer/character.py`  
**Requirements:** R1.1, R1.2, R1.3, R1.4, R1.5, R1.6  
**Description:** Implements character-level tokenization. Builds vocabulary from corpus (or accepts pre-defined character set). Encodes by mapping each character to its ID; unknown characters map to `<UNK>`. Decodes by reverse mapping. Provides `get_vocab()` method.
- [x] Complete

### 4. Character Tokenizer Tests
**Files:** `tests/test_character.py`, `tests/test_round_trip.py` (character subset)  
**Requirements:** R1.5, R3.1, R3.2, R3.3  
**Acceptance Criteria:** Character-level tokenizer section  
**Description:** Tests for encoding/decoding correctness, round-trip identity, empty strings, whitespace preservation, Unicode support, unknown character handling, and vocabulary inspection.
- [x] Complete

### 5. BPE Vocabulary Construction
**File:** `src/tinyllm/tokenizer/bpe.py` (training logic)  
**Requirements:** R2.1, R2.4, R2.7  
**Description:** Implements BPE training algorithm. Initializes vocabulary with all unique characters from corpus (base vocabulary). Iteratively finds most frequent adjacent pair, adds merge rule, applies merge to corpus, repeats until `target_vocab_size` reached. Tie-breaking: lexicographic order on pair tuple. Validates `target_vocab_size >= base_vocab_size`.
- [x] Complete

### 6. BPE Encoding
**File:** `src/tinyllm/tokenizer/bpe.py` (encode method)  
**Requirements:** R2.2, R2.5  
**Description:** Applies learned merge rules to input text in correct precedence order (earlier merges first). Handles unknown characters by falling back to character-level or `<UNK>` per policy. Returns list of token IDs.
- [x] Complete

### 7. BPE Decoding
**File:** `src/tinyllm/tokenizer/bpe.py` (decode method)  
**Requirements:** R2.3, R2.6, R3.5  
**Description:** Converts token IDs back to strings using vocabulary lookup. Concatenates decoded tokens. Validates token IDs are in range; raises `ValueError` for invalid IDs. Handles `<UNK>` token explicitly.
- [x] Complete

### 8. BPE Tokenizer Tests
**Files:** `tests/test_bpe.py`, `tests/test_round_trip.py` (BPE subset)  
**Requirements:** R2.1, R2.6, R2.7  
**Acceptance Criteria:** BPE tokenizer section  
**Description:** Tests for deterministic vocabulary construction (repeated runs produce identical results), merge rule correctness, tie-breaking, encoding/decoding correctness, round-trip identity, unknown character fallback.
- [x] Complete

### 9. Edge Case Tests
**File:** `tests/test_edge_cases.py`  
**Requirements:** R3.1, R3.2, R3.3, R3.4, R3.5  
**Acceptance Criteria:** Testing and validation section  
**Description:** Tests both tokenizers for: empty string handling, whitespace preservation (spaces/tabs/newlines), Unicode edge cases (emojis, CJK), large input (1 MB corpus), invalid token ID during decoding.
- [x] Complete

### 10. Observability and Comparison Demos
**Files:** `examples/observe_vocab.py`, `examples/compare_tokenizers.py`  
**Requirements:** R1.6, R2.8  
**Acceptance Criteria:** Educational observability section  
**Description:**  
- `observe_vocab.py`: CLI tool accepting a tokenizer type (char/bpe) and corpus path. Displays vocabulary, character↔ID mapping (char), merge rules (BPE), and step-by-step encoding trace for a sample string.  
- `compare_tokenizers.py`: CLI tool that tokenizes the same input text with both tokenizers. Reports vocabulary size, token sequence length, and average tokens-per-character for comparison.
- [x] Complete

### 11. Test Fixtures
**File:** `tests/fixtures/sample_corpus.txt`  
**Requirements:** R2.1 (test data)  
**Acceptance Criteria:** BPE tokenizer section (10 KB corpus test)  
**Description:** Small plain-text corpus (~10 KB) for BPE training tests. Should contain repeated phrases to produce meaningful merges. Can be a public-domain text excerpt or generated deterministic content.
- [x] Complete

### 12. Phase 2 Embedding Layer
**File:** `src/tinyllm/embeddings.py`  
**Requirements:** R5.1, R5.2, R5.3, R5.4, R5.5, R5.6, R5.7  
**Description:** Implement one focused `EmbeddingLayer` class using row-major
nested `list[list[float]]` matrices and only the Python standard library. The
constructor is:

```python
EmbeddingLayer(
      vocab_size: int,
      embedding_dim: int,
      max_context_length: int,
      seed: int = 0,
)
```

The public API is deliberately limited to:

- Read-only `vocab_size`, `embedding_dim`, and `max_context_length` properties
   for dimension visibility.
- `lookup_token(token_id: int) -> list[float]` for an independently observable
   token row.
- `lookup_position(position: int) -> list[float]` for an independently
   observable absolute position row.
- `embed(token_ids: Sequence[int]) -> list[list[float]]` for the combined
   element-wise token-plus-position matrix.
- `get_token_table() -> list[list[float]]` and
   `get_position_table() -> list[list[float]]` for deep-copy table inspection.

`embed` must implement exactly
`X[t][d] = E[token_ids[t]][d] + P[t][d]`, with position `t` starting at zero.
The table constructor must use one local `random.Random(seed)` instance, fill
the token table row by row before the position table, and draw every value
from `[-0.02, 0.02]`. It must not read or mutate the module-level random state.
No table update or training API is included in Phase 2.

Validation is part of this module: reject `bool` and other non-integer values
for the three dimensions, token IDs, positions, and seed with `TypeError`;
reject non-positive dimensions, negative seed, negative IDs, out-of-range IDs,
and out-of-range positions with `ValueError`. `embed` accepts an empty finite
sequence and returns `[]` as the nested-list representation of shape `(0, D)`;
it rejects sequences longer than `max_context_length` before construction and
does not pad, truncate, or wrap positions.
- [x] Complete

### 13. Phase 2 Embedding Tests
**File:** `tests/test_embeddings.py`  
**Requirements:** R5.1–R5.7; all Phase 2 acceptance criteria  
**Description:** Add focused pytest coverage for the public API and each
validation branch. Test groups should cover table shapes and float/list
representation; token and position lookup identity against inspected tables;
the exact combined addition rule and zero-based position reuse; empty input;
configuration, token-ID, position, and context-limit exceptions; deep-copy
inspection behavior; and deterministic local seeded initialization, including
unchanged process-global random state. The tests must not require NumPy,
PyTorch, or another tensor package.
- [x] Complete

---

## Review Findings

**Approved (Review Cycle 1 resolved).**

The Reviewer verified the Phase 1 implementation against the requirements,
coding standards, policy decisions, and implementation plan. The Developer
removed the reported dead code and unused imports, confirmed clean compilation
of all source files, and no functional or security findings remain. The scope
audit reported all eight implementation files in scope and no missing planned
paths; its remaining scope-creep entries are pre-existing AISDLC scaffold and
documentation files in this commit-less workspace. Test files and the corpus
fixture remain intentionally deferred to QA in the TESTING phase.

---

## Test Results

**Test Command:** `python -m pytest tests/ -v`

**Result:** 109 passed, 0 failed, 0 errors (1.26s)

**Breakdown by file:**

| Test File | Tests | Passed | Failed |
|-----------|-------|--------|--------|
| `tests/test_character.py` | 26 | 26 | 0 |
| `tests/test_bpe.py` | 26 | 26 | 0 |
| `tests/test_edge_cases.py` | 26 | 26 | 0 |
| `tests/test_round_trip.py` | 31 | 31 | 0 |
| **Total** | **109** | **109** | **0** |

**Coverage by requirement:**
- **R1 (Character tokenizer):** All 7 character-level acceptance criteria pass — encoding/decoding, empty/whitespace/Unicode input, unknown char `<UNK>` mapping, deterministic vocab, round-trip correctness, vocab inspection.
- **R2 (BPE tokenizer):** All 11 BPE acceptance criteria pass — corpus-to-vocab construction, determinism, encoding/decoding, empty/whitespace/unknown char handling, merge rules display, encoding trace, compression comparison, round-trip for 14 diverse strings, tie-breaking verification.
- **R3 (Edge cases):** All 5 edge-case categories pass for both tokenizers — empty input, whitespace preservation (spaces/tabs/newlines), Unicode (emoji/CJK/mixed), 1 MB large input, invalid/negative token ID `ValueError`.
- **Educational observability:** All 3 acceptance criteria pass — vocab display, merge rules + encoding trace, comparison script.
- **Diverse round-trip strings (≥10):** 14 strings tested, all pass for both tokenizers.

---

### Phase 2 QA Status

Phase 2 implementation, review, and executable QA are complete. The `TESTING`
phase check passed, and the repaired scope audit passed with four changed files
in scope and no scope creep or missing files. The corrected
`python -m compileall -q src/tinyllm` build command passed from the repository
root with exit code 0. The focused Phase 2 command
`python -m pytest tests/test_embeddings.py -v` passed 37 tests in 0.06 seconds
on Python 3.11.9 with exit code 0. The full command
`python -m pytest tests/ -v` passed 146 tests in 1.33 seconds on Python 3.11.9
with exit code 0.

| Test File | Tests | Passed | Failed |
|---|---:|---:|---:|
| `tests/test_bpe.py` | 26 | 26 | 0 |
| `tests/test_character.py` | 26 | 26 | 0 |
| `tests/test_edge_cases.py` | 26 | 26 | 0 |
| `tests/test_embeddings.py` | 37 | 37 | 0 |
| `tests/test_round_trip.py` | 31 | 31 | 0 |
| **Total** | **146** | **146** | **0** |

The Phase 2 acceptance criteria are complete. The editor still reports an
import-resolution warning for the test file's `src/` layout import, but the
runtime pytest commands passed and verified that it is not a runtime failure.
The reproducible QA commands were:

```text
powershell -ExecutionPolicy Bypass -File scripts/check-phase.ps1 -Phase TESTING
powershell -ExecutionPolicy Bypass -File scripts/scope-audit.ps1
python -m compileall -q src/tinyllm
python -m pytest tests/test_embeddings.py -v
python -m pytest tests/ -v
```

## Phase 2 - Embeddings

Phase 2 consumes the integer token IDs produced by either completed Phase 1
tokenizer and converts them into dense vectors. The scope is limited to a token
embedding lookup table, learned absolute positional embeddings, and their
element-wise sum. It does not implement attention, masking, transformer blocks,
gradient calculation, optimization, or training.

### R5 - Embedding tables

1. **R5.1 - Token embedding lookup:** Construct a token embedding table `E` with
   `vocab_size` rows and `embedding_dim` columns. For token ID `i`, the lookup
   result is row `E[i]`.
2. **R5.2 - Learned absolute position lookup:** Construct a positional embedding
   table `P` with `max_context_length` rows and `embedding_dim` columns. For an
   input sequence of length `T`, positions are zero-based (`0` through `T - 1`)
   and the positional row for position `t` is `P[t]`.
3. **R5.3 - Combined embeddings:** Provide an operation that returns one output
   row per input token with the exact element-wise rule
   `X[t][d] = E[token_ids[t]][d] + P[t][d]`.
   The output matrix has shape `(T, embedding_dim)`, and token and positional
   lookups remain independently observable for testing and learning.
4. **R5.4 - Empty input:** An empty token sequence is valid and returns an empty
   matrix with the configured `embedding_dim` column contract; it does not
   consume a positional row or raise a context-length error.
5. **R5.5 - Token ID validation:** Every input token ID must be an integer other
   than `bool` and must satisfy `0 <= token_id < vocab_size`. A non-integer ID
   raises `TypeError`; a negative or out-of-range integer raises `ValueError`.
6. **R5.6 - Context validation:** A sequence longer than
   `max_context_length` raises `ValueError`. The implementation must not silently
   truncate, pad, or wrap positions.
7. **R5.7 - Parameter visibility:** The configured token and positional tables,
   their dimensions, and the values used in a combined lookup must be
   inspectable through a programmatic API so the embedding computation can be
   demonstrated without relying on attention or training.

### Phase 2 Acceptance Criteria

- [x] For a configured vocabulary size `V`, embedding dimension `D`, and
   context length `L`, the token table has shape `(V, D)` and the positional
   table has shape `(L, D)`.
- [x] Looking up token ID `i` returns the same row as the `i`th row of the token
   table, and looking up positions `0` through `T - 1` returns the
   corresponding positional rows.
- [x] For a non-empty input, every output element satisfies
   `X[t][d] == E[token_ids[t]][d] + P[t][d]`, and the output shape is
   `(T, D)`.
- [x] Position `0` is used for the first token in every sequence; the same
   position row is reused independently of token identity, and no relative
   or rotary position rule is applied.
- [x] Empty input returns an empty matrix successfully.
- [x] Non-integer, negative, and out-of-range token IDs produce the documented
   exception types; an input longer than `L` is rejected rather than
   truncated or padded.
- [x] Two instances with identical dimensions and seed produce identical token
   and positional values without depending on the process-global random
   state.
- [x] The implementation runs with the repository's Python 3.10+ standard
   library runtime and introduces no runtime dependency on NumPy, PyTorch,
   or another tensor/ML package.

### Phase 2 Policy Decisions

**Matrix layout and representation:** Use row-major nested Python lists of
`float` values for the minimum educational contract. The token table is shaped
`[vocab_size][embedding_dim]`, the positional table is shaped
`[max_context_length][embedding_dim]`, and the combined result is shaped
`[sequence_length][embedding_dim]`. The first index always selects a token or
position row; no implicit transposition is permitted.

**Initialization and determinism:** Accept a non-negative integer `seed` with a
default of `0`. Initialize both tables with a local `random.Random(seed)`
instance, drawing row by row in token-table-then-position-table order from the
uniform interval `[-0.02, 0.02]`. The module-level random generator must not be
read or mutated. The same dimensions and seed must produce equal initial
tables; the values are learnable parameters for a later training phase, but
Phase 2 provides no update or training operation.

**Configuration validation:** `vocab_size`, `embedding_dim`, and
`max_context_length` must be positive integers; `bool` is not accepted as an
integer configuration value. `seed` must be a non-negative integer, with
`TypeError` for the wrong type and `ValueError` for a negative value.

**Input validation and context limit:** Accept a finite sequence of token IDs,
including an empty sequence. Reject non-integer IDs with `TypeError`, reject
IDs outside `[0, vocab_size - 1]` with `ValueError`, and reject a sequence whose
length exceeds `max_context_length` with `ValueError`. There is no implicit
unknown-token conversion, because Phase 1 already defines token ID `0` as
`<UNK>`; there is also no padding, truncation, or position wrapping.

**Maximum context length:** `max_context_length` is a fixed constructor-time
limit for absolute position rows. Valid positions are exactly
`0, 1, ..., max_context_length - 1`; growing the table dynamically is deferred.

**Dependency policy:** Production embedding code must use Python's standard
library only. Nested lists and `random.Random` are intentional teaching tools;
NumPy, PyTorch, external tensor libraries, GPU backends, autograd, and external
embedding packages are out of scope. The existing pytest tooling remains a
development/test dependency and is not a runtime dependency.

### Phase 2 Out of Scope

- Self-attention, causal masking, Q/K/V projections, transformer blocks, or any
  other model architecture.
- Gradient calculation, backpropagation, optimizers, parameter updates, or a
  training loop. The word "learned" describes the parameter tables' intended
  role in later phases, not a Phase 2 training feature.
- Sinusoidal, rotary (RoPE), relative, or dynamically generated positional
  encodings.
- Tokenizer training, vocabulary changes, serialization, batching, padding,
  truncation, GPU acceleration, or performance optimization.

---

## Phase 2 Implementation Plan

**Architect handoff:** Complete. Phase 2 uses one source module and one focused
test module. The direct import for the Developer is
`from tinyllm.embeddings import EmbeddingLayer`; no change to
`src/tinyllm/__init__.py` or the tokenizer package is planned.

### Selected Public API

`EmbeddingLayer` exposes the following contract:

| API | Contract |
|---|---|
| `EmbeddingLayer(vocab_size, embedding_dim, max_context_length, seed=0)` | Validate configuration, then initialize token rows followed by positional rows with a local `random.Random(seed)`. |
| `vocab_size`, `embedding_dim`, `max_context_length` | Read-only dimension properties used to inspect the configured shapes. |
| `lookup_token(token_id)` | Validate and return a copy of `E[token_id]`. |
| `lookup_position(position)` | Validate and return a copy of absolute positional row `P[position]`. |
| `get_token_table()` | Return a deep copy shaped `[vocab_size][embedding_dim]`. |
| `get_position_table()` | Return a deep copy shaped `[max_context_length][embedding_dim]`. |
| `embed(token_ids)` | Validate a finite `Sequence[int]` and return the `(T, D)` nested-list sum of the token and zero-based positional rows. |

The implementation must keep its tables private, return copies from inspection
and individual lookup methods, and provide no update or training operation.
This keeps the values observable while preventing an inspection call from
silently changing later results.

### Requirement-to-Location Map

| Requirement | Implementation location | Focused test location |
|---|---|---|
| R5.1 | `src/tinyllm/embeddings.py`: `EmbeddingLayer.__init__`, `lookup_token`, `get_token_table` | `tests/test_embeddings.py`: token table shape and row lookup tests |
| R5.2 | `src/tinyllm/embeddings.py`: positional table initialization, `lookup_position`, `get_position_table` | `tests/test_embeddings.py`: positional shape, zero-based lookup, and bounds tests |
| R5.3 | `src/tinyllm/embeddings.py`: `embed` element-wise addition using token ID and position index | `tests/test_embeddings.py`: combined shape and exact per-element sum tests |
| R5.4 | `src/tinyllm/embeddings.py`: empty-sequence branch in `embed` | `tests/test_embeddings.py`: empty input returns `[]` without consuming a position |
| R5.5 | `src/tinyllm/embeddings.py`: private token-ID validator used by `embed` and `lookup_token` | `tests/test_embeddings.py`: non-integer, `bool`, negative, and out-of-range ID tests |
| R5.6 | `src/tinyllm/embeddings.py`: context-length check in `embed` before positional construction | `tests/test_embeddings.py`: overlong input is rejected without truncation, padding, or wrapping |
| R5.7 | `src/tinyllm/embeddings.py`: dimension properties, table accessors, independent lookups, and `embed` | `tests/test_embeddings.py`: table/lookup inspection, copy isolation, and combined-value observability tests |

Constructor validation and direct positional bounds validation are also owned
by `src/tinyllm/embeddings.py` and covered in the validation tests in
`tests/test_embeddings.py`. Configuration rules are: dimensions must be
positive non-`bool` integers; seed must be a non-negative non-`bool` integer;
wrong types raise `TypeError`; invalid numeric values raise `ValueError`.

### Acceptance-Criteria Map

| Acceptance criterion | Implementation location | Test or validation location |
|---|---|---|
| Tables have shapes `(V, D)` and `(L, D)` | `EmbeddingLayer.__init__`, `get_token_table`, `get_position_table`, and dimension properties | `tests/test_embeddings.py`: table shape and nested-list/float representation |
| Token and position lookups equal their table rows | `lookup_token` and `lookup_position` | `tests/test_embeddings.py`: lookup identity against inspected tables |
| Combined output follows the exact addition rule and shape `(T, D)` | `embed` | `tests/test_embeddings.py`: element-wise formula for multiple IDs and positions |
| First token uses position `0`, with absolute position reuse and no relative/RoPE rule | `embed` uses `P[t]` for zero-based `t` | `tests/test_embeddings.py`: position-zero reuse for sequences with different first token IDs |
| Empty input returns an empty matrix successfully | Empty branch in `embed` | `tests/test_embeddings.py`: empty sequence succeeds and returns `[]` |
| Invalid IDs and overlong input raise documented exceptions | Configuration, token-ID, position, and context validators in `embeddings.py` | `tests/test_embeddings.py`: exception type tests for each invalid category |
| Same dimensions and seed reproduce values without changing global random state | Local `random.Random(seed)` and documented token-then-position fill order | `tests/test_embeddings.py`: repeatability, fill-order/value-range, and global-state isolation tests |
| Python 3.10+ standard-library runtime with nested lists and no ML dependency | `src/tinyllm/embeddings.py`: `random` plus built-in/typing APIs only | `tests/test_embeddings.py`: nested-list/float contract; `python -m compileall -q src/tinyllm` is the build gate and source imports are reviewed for dependency compliance |

### Scope and Drift Handoff

The Phase 2 change set includes the following planned implementation and
workflow/config files:

- `src/tinyllm/embeddings.py`
- `tests/test_embeddings.py`
- `.github/sdlc-config.yml`
- `scripts/scope-audit.ps1`
- `docs/spec.md`

No example script, fixture, package initializer, tokenizer module, or runtime
dependency change is needed for R5.1–R5.7. The existing commands remain the
authoritative gates: `python -m compileall -q src/tinyllm` and
`pytest tests/ -v`.

Pre-CODING drift check against the actual workspace is clean:

- `src/` contains the six documented Phase 1 Python files and no unplanned
   source files. `src/tinyllm/embeddings.py` is not present yet, as expected
   before the Developer enters CODING.
- `tests/` contains the four documented Phase 1 test modules and the planned
   corpus fixture. `tests/test_embeddings.py` is not present yet, as expected
   before implementation.
- No Phase 1 filename or location differs from the main File Structure, and no
   existing `src/` or `tests/` file is being removed or repurposed.

The plan is complete and names every Phase 2 source, test, and authorized
workflow file. The
Supervisor advanced `Current State` to `CODING` for implementation, and then
to `TESTING` after the Reviewer approved the implementation.

### Phase 2 Review Cycle 1

The Reviewer found no source implementation defect. Changes were requested for
two focused coverage gaps in `tests/test_embeddings.py`: invalid token IDs must
also be exercised through `embed()`, and the tests must assert the required
nested-list representation for inspected tables and combined output. The
Developer must address those gaps before the next review. The scope audit must
also classify the expected `docs/spec.md` workflow update as planned.

**Approved (Review Cycle 1 resolved).**

The Reviewer re-reviewed the implementation and tests after the Developer
addressed both findings. No implementation or test defects remain. The source
matches R5.1–R5.7, the tests cover the documented validation and representation
contracts, and Phase 1 compatibility is preserved. The Reviewer could not run
the PowerShell scope audit, `pytest`, or the configured build command because
command execution was unavailable; those checks remain QA responsibilities.

## Deployment Readiness

**Permanently skipped.** The deployment readiness gate is disabled in
`.github/sdlc-config.yml` because this project is not being deployed. No
deployment-readiness review is required for this repository unless that project
policy changes explicitly.

| # | Check | Status | Detail |
|---|-------|--------|--------|
| 1 | Build   | N/A | Deployment readiness skipped. |
| 2 | Tests   | N/A | Deployment readiness permanently skipped; Phase 2 tests passed separately. |
| 3 | Secrets | N/A | Deployment readiness skipped. |
| 4 | Config  | N/A | Deployment readiness skipped. |
| 5 | Deps    | N/A | Deployment readiness skipped. |
| 6 | Cleanup | N/A | Deployment readiness skipped. |
