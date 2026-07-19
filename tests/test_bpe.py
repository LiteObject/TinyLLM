"""
BPE tokenizer tests.

Maps tests to R2 requirements and BPE tokenizer acceptance criteria.
"""

import sys
from pathlib import Path

# Add src to path for test-local imports (src/ layout without installed package)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer.bpe import BPETokenizer
from tinyllm.tokenizer.vocab import UNK_TOKEN, UNK_ID


class TestBPEVocabularyConstruction:
    """Test R2.1, R2.4, R2.7 — Vocabulary construction from corpus."""

    def test_base_vocabulary_includes_all_characters(self):
        """R2.4 — Base vocabulary includes all unique characters from corpus."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=10)
        vocab = tokenizer.get_vocab()
        # <UNK> + 'a', 'b', 'c'
        assert UNK_TOKEN in vocab
        assert "a" in vocab
        assert "b" in vocab
        assert "c" in vocab

    def test_vocabulary_deterministic(self):
        """R2.1, AC — Repeated runs produce identical results."""
        corpus = "aaabbbccc"
        tokenizer1 = BPETokenizer(corpus, target_vocab_size=10)
        tokenizer2 = BPETokenizer(corpus, target_vocab_size=10)

        assert tokenizer1.get_vocab() == tokenizer2.get_vocab()
        assert tokenizer1.get_merges() == tokenizer2.get_merges()

    def test_merges_applied_until_target_size(self):
        """R2.1 — Merging continues until target vocabulary size is reached."""
        corpus = "aaabbbccc"
        target_size = 10
        tokenizer = BPETokenizer(corpus, target_vocab_size=target_size)
        assert tokenizer.get_vocab_size() == target_size

    def test_target_vocab_size_validation(self):
        """R2.1 — target_vocab_size must be >= base vocabulary size."""
        corpus = "abcdef"  # 6 unique chars + <UNK> = 7 base tokens
        try:
            BPETokenizer(corpus, target_vocab_size=5)  # Too small
            assert False, "Expected ValueError for too-small target_vocab_size"
        except ValueError as e:
            assert "target_vocab_size" in str(e)
            assert "base vocabulary size" in str(e)

    def test_merge_rules_ordered(self):
        """R2.1 — Merge rules are recorded in application order."""
        corpus = "aaabbbccc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        merges = tokenizer.get_merges()
        # Should have 8 - 4 = 4 merges (4 base tokens: <UNK>, a, b, c)
        assert len(merges) == 4

    def test_lexicographic_tie_breaking(self):
        """R2.7, AC — Ties are broken lexicographically on pair tuple."""
        # Create corpus where 'ab' and 'cd' have identical frequency
        corpus = "ababcdcd"
        tokenizer = BPETokenizer(corpus, target_vocab_size=7)
        merges = tokenizer.get_merges()

        # First merge should be ('a', 'b') because ('a', 'b') < ('c', 'd')
        assert merges[0] == ("a", "b")

    def test_repeated_pair_merges(self):
        """R2.1 — Most frequent pair is merged first."""
        corpus = "aaaaabbbcc"  # 'aa' most frequent, then 'bb'
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        merges = tokenizer.get_merges()

        # First merge should create 'aa' (most frequent pair)
        assert merges[0] == ("a", "a")

    def test_get_merges_returns_copy(self):
        """get_merges() returns a copy (caller cannot mutate internal state)."""
        corpus = "aaabbb"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        merges1 = tokenizer.get_merges()
        merges1.append(("x", "y"))
        merges2 = tokenizer.get_merges()
        assert len(merges2) < len(merges1)


class TestBPEEncoding:
    """Test R2.2, R2.5 — Encoding with learned BPE merges."""

    def test_encode_applies_merges_in_order(self):
        """R2.2 — Encoding applies merge rules in correct precedence order."""
        corpus = "aaabbb"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)

        # Should merge 'aa' first, then potentially 'aaa'
        tokens = tokenizer.encode("aaa")
        # Number of tokens should be less than 3 (character-level)
        assert len(tokens) < 3

    def test_encode_empty_string(self):
        """R3.1 — Empty string encodes to empty sequence."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        tokens = tokenizer.encode("")
        assert tokens == []

    def test_encode_whitespace(self):
        """R3.2 — Whitespace is preserved in encoding."""
        corpus = "ab \t\n"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        tokens = tokenizer.encode("a b")
        # Space should be encoded
        assert len(tokens) >= 3

    def test_encode_unknown_character(self):
        """R2.5 — Unknown characters map to <UNK> token (ID 0)."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        tokens = tokenizer.encode("axz")  # 'x' and 'z' not in corpus

        # 'a' is known, 'x' and 'z' are unknown
        assert tokens[0] != UNK_ID  # 'a' is known
        assert tokens[1] == UNK_ID  # 'x' is unknown
        assert tokens[2] == UNK_ID  # 'z' is unknown

    def test_encode_respects_merge_precedence(self):
        """R2.2 — Earlier merges take precedence over later merges."""
        corpus = "aaabbb"
        tokenizer = BPETokenizer(corpus, target_vocab_size=7)

        # If 'aa' merges before 'aaa', encoding 'aaa' should use 'aa' merge
        tokens = tokenizer.encode("aaa")

        # Verify merge was applied (fewer tokens than character-level)
        assert len(tokens) <= 2  # At most 'aa' + 'a' or 'aaa' if that merged


class TestBPEDecoding:
    """Test R2.3, R2.6, R3.5 — Decoding token IDs to text."""

    def test_decode_simple_tokens(self):
        """R2.3 — Decode reconstructs multi-character tokens correctly."""
        corpus = "aaabbb"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        tokens = tokenizer.encode("aaa")
        decoded = tokenizer.decode(tokens)
        assert decoded == "aaa"

    def test_decode_empty_sequence(self):
        """R3.1 — Empty sequence decodes to empty string."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        decoded = tokenizer.decode([])
        assert decoded == ""

    def test_decode_whitespace(self):
        """R3.2 — Whitespace is preserved in decoding."""
        corpus = "ab \t\n"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        original = "a b\ta\nb"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_decode_unk_token(self):
        """R2.5 — <UNK> token (ID 0) decodes to literal '<UNK>' string."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        decoded = tokenizer.decode([UNK_ID])
        assert decoded == UNK_TOKEN

    def test_decode_invalid_token_id(self):
        """R3.5 — Invalid token ID raises ValueError with clear message."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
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
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)

        try:
            tokenizer.decode([-5])
            assert False, "Expected ValueError for negative token ID"
        except ValueError as e:
            assert "-5" in str(e)


class TestBPERoundTrip:
    """Test R2.6 — Round-trip correctness: decode(encode(text)) == text."""

    def test_round_trip_known_text(self):
        """AC: decode(encode(text)) == text for text within vocabulary coverage."""
        corpus = "hello world"
        tokenizer = BPETokenizer(corpus, target_vocab_size=20)
        original = "hello world"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_empty_string(self):
        """AC: Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = ""
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_whitespace(self):
        """AC: Whitespace round-trips correctly."""
        corpus = " \t\n"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = " \t\n"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_with_unknown_characters(self):
        """R2.5 — Unknown characters become '<UNK>' in round-trip."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = "axyz"  # 'x', 'y', 'z' are unknown
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        # 'a' is preserved, unknown chars become '<UNK>'
        assert decoded == f"a{UNK_TOKEN}{UNK_TOKEN}{UNK_TOKEN}"


class TestBPEObservability:
    """Test R2.8 — Educational observability features."""

    def test_trace_encoding_includes_initial_state(self):
        """R2.8 — trace_encoding() shows initial character-level tokenization."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        trace = tokenizer.trace_encoding("abc")

        # First entry should be initial state (merge_index=-1)
        assert trace[0][0] == -1
        assert trace[0][1] == ["a", "b", "c"]

    def test_trace_encoding_shows_merge_steps(self):
        """R2.8 — trace_encoding() shows step-by-step merge application."""
        corpus = "aaabbb"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        trace = tokenizer.trace_encoding("aaa")

        # Should have at least initial state
        assert len(trace) >= 1
        # Each trace entry is (merge_index, tokens)
        for merge_idx, tokens in trace:
            assert isinstance(merge_idx, int)
            assert isinstance(tokens, list)


class TestBPECompressionComparison:
    """Test AC — BPE produces shorter sequences than character-level."""

    def test_bpe_compression_on_repeated_text(self):
        """AC: BPE produces fewer tokens than character-level on natural text."""
        # Use a corpus with repeated patterns
        corpus = "the quick brown fox jumps over the lazy dog " * 5
        tokenizer = BPETokenizer(corpus, target_vocab_size=100)

        test_text = "the quick brown fox jumps over the lazy dog"
        bpe_tokens = tokenizer.encode(test_text)

        # Character-level would produce 44 tokens (length of test_text)
        char_token_count = len(test_text)

        # BPE should produce fewer tokens due to merging frequent pairs
        assert len(bpe_tokens) < char_token_count
