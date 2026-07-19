"""
Character tokenizer tests.

Maps tests to R1 requirements and Character-level tokenizer acceptance criteria.
"""

import sys
from pathlib import Path

# Add src to path for test-local imports (src/ layout without installed package)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer.character import CharacterTokenizer
from tinyllm.tokenizer.vocab import UNK_TOKEN, UNK_ID


class TestCharacterEncoding:
    """Test R1.1 — Encoding: text to token IDs."""

    def test_encode_simple_text(self):
        """Character tokenizer encodes text to unique IDs per character."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("abc")
        assert len(tokens) == 3
        assert len(set(tokens)) == 3  # All unique

    def test_encode_repeated_characters(self):
        """Same character produces same token ID."""
        corpus = "ab"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("aabbaa")
        assert tokens[0] == tokens[1]
        assert tokens[2] == tokens[3]
        assert tokens[4] == tokens[5]

    def test_encode_empty_string(self):
        """R3.1 — Empty input produces empty token sequence."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("")
        assert tokens == []

    def test_encode_whitespace(self):
        """R3.2 — Whitespace characters are encoded (not stripped)."""
        corpus = "ab \t\n"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("a b\ta\nb")
        # Space, tab, and newline should all be present as distinct tokens
        assert len(tokens) == 7
        space_id = tokenizer.vocab[" "]
        tab_id = tokenizer.vocab["\t"]
        newline_id = tokenizer.vocab["\n"]
        assert tokens[1] == space_id
        assert tokens[3] == tab_id
        assert tokens[5] == newline_id

    def test_encode_unicode(self):
        """R3.3 — Unicode characters are encoded as unique code points."""
        corpus = "hello世界🎉"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("hello世界🎉")
        assert len(tokens) == 8  # 5 ASCII + 2 CJK + 1 emoji
        assert tokenizer.vocab["世"] != tokenizer.vocab["界"]
        assert tokenizer.vocab["🎉"] in tokenizer.vocab.values()

    def test_encode_unknown_character(self):
        """R1.4 — Unknown characters map to <UNK> token (ID 0)."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("axz")  # 'x' and 'z' not in corpus
        assert tokens[0] != UNK_ID  # 'a' is known
        assert tokens[1] == UNK_ID  # 'x' is unknown
        assert tokens[2] == UNK_ID  # 'z' is unknown


class TestCharacterDecoding:
    """Test R1.2 — Decoding: token IDs to text."""

    def test_decode_simple_tokens(self):
        """Decode produces original text for known characters."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("abc")
        text = tokenizer.decode(tokens)
        assert text == "abc"

    def test_decode_empty_sequence(self):
        """R3.1 — Empty token sequence decodes to empty string."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        text = tokenizer.decode([])
        assert text == ""

    def test_decode_whitespace(self):
        """R3.2 — Whitespace is preserved in decoding."""
        corpus = "ab \t\n"
        tokenizer = CharacterTokenizer(corpus)
        original = "a b\ta\nb"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_decode_unicode(self):
        """R3.3 — Unicode characters decode correctly."""
        corpus = "hello世界🎉"
        tokenizer = CharacterTokenizer(corpus)
        original = "hello世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_decode_unk_token(self):
        """R1.4 — <UNK> token (ID 0) decodes to literal '<UNK>' string."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        text = tokenizer.decode([UNK_ID])
        assert text == UNK_TOKEN

    def test_decode_invalid_token_id(self):
        """R3.5 — Invalid token ID raises ValueError with clear message."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        vocab_size = tokenizer.get_vocab_size()
        invalid_id = vocab_size + 10

        try:
            tokenizer.decode([invalid_id])
            assert False, "Expected ValueError for invalid token ID"
        except ValueError as e:
            assert str(invalid_id) in str(e)
            assert "outside valid range" in str(e)

    def test_decode_negative_token_id(self):
        """R3.5 — Negative token ID raises ValueError."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)

        try:
            tokenizer.decode([-1])
            assert False, "Expected ValueError for negative token ID"
        except ValueError as e:
            assert "-1" in str(e)


class TestCharacterVocabulary:
    """Test R1.3, R1.6 — Vocabulary construction and inspection."""

    def test_vocabulary_deterministic(self):
        """R1.3 — Vocabulary is deterministic (sorted order)."""
        corpus = "bcabc"
        tokenizer1 = CharacterTokenizer(corpus)
        tokenizer2 = CharacterTokenizer(corpus)
        assert tokenizer1.get_vocab() == tokenizer2.get_vocab()

    def test_vocabulary_sorted_assignment(self):
        """R1.3 — Character IDs assigned in sorted order."""
        corpus = "zyx"
        tokenizer = CharacterTokenizer(corpus)
        vocab = tokenizer.get_vocab()
        # <UNK> is always ID 0
        assert vocab[UNK_TOKEN] == 0
        # Characters assigned in sorted order starting from 1
        assert vocab["x"] < vocab["y"] < vocab["z"]

    def test_vocabulary_includes_unk(self):
        """R1.4 — Vocabulary always includes <UNK> token at ID 0."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        vocab = tokenizer.get_vocab()
        assert UNK_TOKEN in vocab
        assert vocab[UNK_TOKEN] == UNK_ID

    def test_get_vocab_returns_copy(self):
        """R1.6 — get_vocab() returns a copy (caller cannot mutate internal state)."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        vocab1 = tokenizer.get_vocab()
        vocab1["new_char"] = 999
        vocab2 = tokenizer.get_vocab()
        assert "new_char" not in vocab2

    def test_vocab_size_includes_unk(self):
        """Vocabulary size includes <UNK> token."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        # 3 characters + <UNK>
        assert tokenizer.get_vocab_size() == 4

    def test_len_returns_vocab_size(self):
        """len(tokenizer) returns vocabulary size."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        assert len(tokenizer) == tokenizer.get_vocab_size()


class TestCharacterRoundTrip:
    """Test R1.5 — Round-trip correctness: decode(encode(text)) == text."""

    def test_round_trip_known_characters(self):
        """AC: decode(encode(text)) == text for all characters in vocabulary."""
        corpus = "Hello, world!"
        tokenizer = CharacterTokenizer(corpus)
        original = "Hello, world!"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_empty_string(self):
        """AC: Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        original = ""
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_whitespace_only(self):
        """AC: Whitespace-only string round-trips correctly."""
        corpus = " \t\n"
        tokenizer = CharacterTokenizer(corpus)
        original = " \t\n \t\n"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_unicode(self):
        """AC: Unicode string round-trips correctly."""
        corpus = "hello世界🎉émoji"
        tokenizer = CharacterTokenizer(corpus)
        original = "hello世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_with_unknown_characters(self):
        """R1.4 — Unknown characters become '<UNK>' in round-trip."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        original = "axyz"  # 'x', 'y', 'z' are unknown
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        # 'a' is preserved, unknown chars become '<UNK>'
        assert decoded == f"a{UNK_TOKEN}{UNK_TOKEN}{UNK_TOKEN}"
