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

**This specification covers Phase 1 (Tokenizer) only.** Subsequent phases
(embeddings, attention, etc.) will be addressed in future iterations.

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
- `typing` — type hints for educational clarity
- `pathlib` — file I/O
- `json` — vocabulary inspection output format

**Testing:** pytest 8.x
- `pytest-cov` — coverage reporting (dev dependency)

**Build Command:** `python -m py_compile src/tinyllm/**/*.py`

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
tests/
examples/compare_tokenizers.py
examples/observe_vocab.py
```

**Description:**
- `src/tinyllm/tokenizer/base.py` — Abstract base class defining the tokenizer interface (encode, decode, vocab methods).
- `src/tinyllm/tokenizer/character.py` — Character-level tokenizer implementation (R1.x).
- `src/tinyllm/tokenizer/bpe.py` — BPE tokenizer implementation (R2.x).
- `src/tinyllm/tokenizer/vocab.py` — Shared vocabulary utilities (ID mapping, `<UNK>` handling).
- `tests/test_character.py` — Character tokenizer unit tests.
- `tests/test_bpe.py` — BPE tokenizer unit tests (determinism, merging, encoding/decoding).
- `tests/test_edge_cases.py` — Tests for R3.1–R3.5 (empty strings, whitespace, Unicode, large inputs, invalid IDs).
- `tests/test_round_trip.py` — Round-trip correctness tests for both tokenizers.
- `tests/fixtures/sample_corpus.txt` — Small (10 KB) text corpus for BPE training tests.
- `examples/compare_tokenizers.py` — CLI script comparing character vs. BPE tokenization (AC: Educational observability).
- `examples/observe_vocab.py` — CLI script to inspect vocabulary and trace encoding steps (R1.6, R2.8).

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

## Deployment Readiness

**Skipped for Phase 1 by user request.** The deployment readiness gate remains
disabled in `.github/sdlc-config.yml`, and no deployment-readiness review was
performed. This project is not being prepared for deployment at this stage.

| # | Check | Status | Detail |
|---|-------|--------|--------|
| 1 | Build   | N/A | Deployment readiness skipped. |
| 2 | Tests   | N/A | Deployment readiness skipped; Phase 1 tests passed separately. |
| 3 | Secrets | N/A | Deployment readiness skipped. |
| 4 | Config  | N/A | Deployment readiness skipped. |
| 5 | Deps    | N/A | Deployment readiness skipped. |
| 6 | Cleanup | N/A | Deployment readiness skipped. |
