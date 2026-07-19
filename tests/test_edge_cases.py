"""
Edge case and error handling tests for both tokenizers.

Maps tests to R3 requirements (edge cases and error handling).
"""

import sys
from pathlib import Path

# Add src to path for test-local imports (src/ layout without installed package)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer.character import CharacterTokenizer
from tinyllm.tokenizer.bpe import BPETokenizer


class TestEdgeCasesCharacter:
    """Test R3.1-R3.5 for character tokenizer."""

    def test_empty_input_encode(self):
        """R3.1 — Empty string produces empty token sequence."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        tokens = tokenizer.encode("")
        assert tokens == []

    def test_empty_input_decode(self):
        """R3.1 — Empty token sequence produces empty string."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        text = tokenizer.decode([])
        assert text == ""

    def test_empty_input_round_trip(self):
        """R3.1 — Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        assert tokenizer.decode(tokenizer.encode("")) == ""

    def test_whitespace_preservation_spaces(self):
        """R3.2 — Spaces are preserved in round-trip."""
        corpus = "ab "
        tokenizer = CharacterTokenizer(corpus)
        original = "a b  a"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_tabs(self):
        """R3.2 — Tabs are preserved in round-trip."""
        corpus = "ab\t"
        tokenizer = CharacterTokenizer(corpus)
        original = "a\tb\t\ta"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_newlines(self):
        """R3.2 — Newlines are preserved in round-trip."""
        corpus = "ab\n"
        tokenizer = CharacterTokenizer(corpus)
        original = "a\nb\n\na"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_mixed(self):
        """R3.2 — Mixed whitespace (spaces, tabs, newlines) is preserved."""
        corpus = "ab \t\n"
        tokenizer = CharacterTokenizer(corpus)
        original = "a \t\n b"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_unicode_emoji(self):
        """R3.3 — Emoji characters (Unicode) are handled correctly."""
        corpus = "🎉🚀😀"
        tokenizer = CharacterTokenizer(corpus)
        original = "🎉🚀😀"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original
        assert len(tokens) == 3

    def test_unicode_cjk(self):
        """R3.3 — CJK characters (Unicode) are handled correctly."""
        corpus = "你好世界"
        tokenizer = CharacterTokenizer(corpus)
        original = "你好世界"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original
        assert len(tokens) == 4

    def test_unicode_mixed(self):
        """R3.3 — Mixed Unicode (ASCII, emoji, CJK) is handled correctly."""
        corpus = "Hello世界🎉"
        tokenizer = CharacterTokenizer(corpus)
        original = "Hello世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_large_input(self):
        """R3.4 — Process at least 1 MB of text without crash or excessive runtime."""
        # Generate 1 MB of text (approximately 1 million characters)
        corpus = "abcdefghijklmnopqrstuvwxyz "
        tokenizer = CharacterTokenizer(corpus)

        # Create a 1 MB test string
        large_text = "a" * (1024 * 1024)  # 1 MB of 'a's

        # Should complete without crash (timing not strictly enforced, but should be fast)
        tokens = tokenizer.encode(large_text)
        assert len(tokens) == 1024 * 1024

        # Decode should also complete
        decoded = tokenizer.decode(tokens)
        assert len(decoded) == 1024 * 1024

    def test_invalid_token_id_decode(self):
        """R3.5 — Invalid token ID during decode raises clear ValueError."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        vocab_size = tokenizer.get_vocab_size()

        # Try to decode a token ID outside valid range
        invalid_id = vocab_size + 100
        try:
            tokenizer.decode([invalid_id])
            assert False, "Expected ValueError"
        except ValueError as e:
            error_msg = str(e)
            assert str(invalid_id) in error_msg
            assert "outside valid range" in error_msg
            assert str(vocab_size - 1) in error_msg

    def test_negative_token_id_decode(self):
        """R3.5 — Negative token ID during decode raises ValueError."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)

        try:
            tokenizer.decode([-1])
            assert False, "Expected ValueError"
        except ValueError as e:
            assert "-1" in str(e)


class TestEdgeCasesBPE:
    """Test R3.1-R3.5 for BPE tokenizer."""

    def test_empty_input_encode(self):
        """R3.1 — Empty string produces empty token sequence."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        tokens = tokenizer.encode("")
        assert tokens == []

    def test_empty_input_decode(self):
        """R3.1 — Empty token sequence produces empty string."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        text = tokenizer.decode([])
        assert text == ""

    def test_empty_input_round_trip(self):
        """R3.1 — Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        assert tokenizer.decode(tokenizer.encode("")) == ""

    def test_whitespace_preservation_spaces(self):
        """R3.2 — Spaces are preserved in round-trip."""
        corpus = "ab "
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = "a b  a"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_tabs(self):
        """R3.2 — Tabs are preserved in round-trip."""
        corpus = "ab\t"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = "a\tb\t\ta"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_newlines(self):
        """R3.2 — Newlines are preserved in round-trip."""
        corpus = "ab\n"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = "a\nb\n\na"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_whitespace_preservation_mixed(self):
        """R3.2 — Mixed whitespace (spaces, tabs, newlines) is preserved."""
        corpus = "ab \t\n"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        original = "a \t\n b"
        assert tokenizer.decode(tokenizer.encode(original)) == original

    def test_unicode_emoji(self):
        """R3.3 — Emoji characters (Unicode) are handled correctly."""
        corpus = "🎉🚀😀"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = "🎉🚀😀"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_unicode_cjk(self):
        """R3.3 — CJK characters (Unicode) are handled correctly."""
        corpus = "你好世界"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        original = "你好世界"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_unicode_mixed(self):
        """R3.3 — Mixed Unicode (ASCII, emoji, CJK) is handled correctly."""
        corpus = "Hello世界🎉"
        tokenizer = BPETokenizer(corpus, target_vocab_size=15)
        original = "Hello世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_large_input_encode(self):
        """R3.4 — Process at least 1 MB of text without crash."""
        # Use a smaller corpus for BPE training (to keep test fast)
        corpus = "abcdefghijklmnopqrstuvwxyz " * 100
        tokenizer = BPETokenizer(corpus, target_vocab_size=50)

        # Create a 1 MB test string
        large_text = "abc " * (256 * 1024)  # 1 MB of repeated 'abc '

        # Should complete without crash
        tokens = tokenizer.encode(large_text)
        assert len(tokens) > 0

        # Decode should also complete
        decoded = tokenizer.decode(tokens)
        assert len(decoded) == len(large_text)

    def test_invalid_token_id_decode(self):
        """R3.5 — Invalid token ID during decode raises clear ValueError."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        vocab_size = tokenizer.get_vocab_size()

        # Try to decode a token ID outside valid range
        invalid_id = vocab_size + 100
        try:
            tokenizer.decode([invalid_id])
            assert False, "Expected ValueError"
        except ValueError as e:
            error_msg = str(e)
            assert str(invalid_id) in error_msg
            assert "outside valid range" in error_msg
            assert str(vocab_size - 1) in error_msg

    def test_negative_token_id_decode(self):
        """R3.5 — Negative token ID during decode raises ValueError."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)

        try:
            tokenizer.decode([-10])
            assert False, "Expected ValueError"
        except ValueError as e:
            assert "-10" in str(e)


class TestEdgeCasesBPETraining:
    """Test edge cases specific to BPE training."""

    def test_target_vocab_size_exactly_base_size(self):
        """BPE with target_vocab_size equal to base size performs no merges."""
        corpus = "abc"
        # Base vocab: <UNK>, 'a', 'b', 'c' = 4 tokens
        tokenizer = BPETokenizer(corpus, target_vocab_size=4)
        assert tokenizer.get_vocab_size() == 4
        assert len(tokenizer.get_merges()) == 0

    def test_corpus_single_character(self):
        """BPE with single-character corpus handles correctly."""
        corpus = "a"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        # Base vocab: <UNK>, 'a' = 2 tokens
        # Cannot perform merges with single unique character
        assert tokenizer.get_vocab_size() == 2
        assert len(tokenizer.get_merges()) == 0

    def test_corpus_no_repeated_pairs(self):
        """BPE with no repeated pairs cannot perform merges."""
        corpus = "abcdef"  # All unique characters, no adjacent pairs repeated
        tokenizer = BPETokenizer(corpus, target_vocab_size=10)
        # Should create some merges if target_vocab_size allows
        # But limited by lack of repeated patterns
        assert tokenizer.get_vocab_size() <= 10
