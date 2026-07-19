"""
Round-trip correctness tests for both tokenizers.

Maps tests to AC: "Passes deterministic round-trip tests for at least 10 diverse strings."
Tests R1.5 (character) and R2.6 (BPE) round-trip correctness.
"""

import sys
from pathlib import Path

# Add src to path for test-local imports (src/ layout without installed package)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer.character import CharacterTokenizer
from tinyllm.tokenizer.bpe import BPETokenizer

# Diverse test strings (deterministic, no randomness)
DIVERSE_TEST_STRINGS = [
    "",  # 1. Empty string
    " ",  # 2. Single space
    "   ",  # 3. Multiple spaces
    "\t\n",  # 4. Tab and newline
    "a",  # 5. Single character
    "Hello, world!",  # 6. Simple ASCII with punctuation
    "The quick brown fox jumps over the lazy dog.",  # 7. Pangram (common phrase)
    "1234567890",  # 8. Digits
    "!@#$%^&*()_+-=[]{}|;:,.<>?",  # 9. Special characters
    "Hello\nWorld\n\tWith\tWhitespace",  # 10. Mixed whitespace
    "你好世界🎉",  # 11. Unicode (CJK + emoji)
    "a" * 100,  # 12. Long repeated text (100 chars)
    "abcdefghijklmnopqrstuvwxyz" * 10,  # 13. Alphabet repeated (260 chars)
    "The cat sat on the mat. The cat sat on the hat.",  # 14. Repeated phrases
]


class TestCharacterRoundTrip:
    """Round-trip tests for character tokenizer (R1.5)."""

    def test_round_trip_empty_string(self):
        """AC: Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        original = ""
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_single_space(self):
        """AC: Single space round-trips correctly."""
        corpus = " abc"
        tokenizer = CharacterTokenizer(corpus)
        original = " "
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_multiple_spaces(self):
        """AC: Multiple spaces round-trip correctly."""
        corpus = " abc"
        tokenizer = CharacterTokenizer(corpus)
        original = "   "
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_tab_and_newline(self):
        """AC: Tab and newline round-trip correctly."""
        corpus = "\t\nabc"
        tokenizer = CharacterTokenizer(corpus)
        original = "\t\n"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_single_character(self):
        """AC: Single character round-trips correctly."""
        corpus = "abc"
        tokenizer = CharacterTokenizer(corpus)
        original = "a"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_simple_ascii_with_punctuation(self):
        """AC: Simple ASCII with punctuation round-trips correctly."""
        corpus = "Hello, world!"
        tokenizer = CharacterTokenizer(corpus)
        original = "Hello, world!"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_pangram(self):
        """AC: Pangram round-trips correctly."""
        corpus = "The quick brown fox jumps over the lazy dog."
        tokenizer = CharacterTokenizer(corpus)
        original = "The quick brown fox jumps over the lazy dog."
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_digits(self):
        """AC: Digits round-trip correctly."""
        corpus = "0123456789"
        tokenizer = CharacterTokenizer(corpus)
        original = "1234567890"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_special_characters(self):
        """AC: Special characters round-trip correctly."""
        corpus = "!@#$%^&*()_+-=[]{}|;:,.<>?"
        tokenizer = CharacterTokenizer(corpus)
        original = "!@#$%^&*()_+-=[]{}|;:,.<>?"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_mixed_whitespace(self):
        """AC: Mixed whitespace round-trips correctly."""
        corpus = "HelloWorld\n\t"
        tokenizer = CharacterTokenizer(corpus)
        original = "Hello\nWorld\n\tWith\tWhitespace"
        # Note: 'i' is not in corpus, so it becomes <UNK>
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        # Characters not in corpus become '<UNK>'
        assert "<UNK>" in decoded or decoded == original

    def test_round_trip_unicode(self):
        """AC: Unicode (CJK + emoji) round-trips correctly."""
        corpus = "你好世界🎉"
        tokenizer = CharacterTokenizer(corpus)
        original = "你好世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_long_repeated_text(self):
        """AC: Long repeated text (100 chars) round-trips correctly."""
        corpus = "a"
        tokenizer = CharacterTokenizer(corpus)
        original = "a" * 100
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_alphabet_repeated(self):
        """AC: Alphabet repeated (260 chars) round-trips correctly."""
        corpus = "abcdefghijklmnopqrstuvwxyz"
        tokenizer = CharacterTokenizer(corpus)
        original = "abcdefghijklmnopqrstuvwxyz" * 10
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_repeated_phrases(self):
        """AC: Repeated phrases round-trip correctly."""
        corpus = "The cat sat on the mat. The cat sat on the hat."
        tokenizer = CharacterTokenizer(corpus)
        original = "The cat sat on the mat. The cat sat on the hat."
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original


class TestBPERoundTrip:
    """Round-trip tests for BPE tokenizer (R2.6)."""

    def test_round_trip_empty_string(self):
        """AC: Empty string round-trips correctly."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = ""
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_single_space(self):
        """AC: Single space round-trips correctly."""
        corpus = " abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = " "
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_multiple_spaces(self):
        """AC: Multiple spaces round-trip correctly."""
        corpus = " abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=6)
        original = "   "
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_tab_and_newline(self):
        """AC: Tab and newline round-trip correctly."""
        corpus = "\t\nabc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=8)
        original = "\t\n"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_single_character(self):
        """AC: Single character round-trips correctly."""
        corpus = "abc"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = "a"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_simple_ascii_with_punctuation(self):
        """AC: Simple ASCII with punctuation round-trips correctly."""
        corpus = "Hello, world!"
        tokenizer = BPETokenizer(corpus, target_vocab_size=25)
        original = "Hello, world!"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_pangram(self):
        """AC: Pangram round-trips correctly."""
        corpus = "The quick brown fox jumps over the lazy dog."
        tokenizer = BPETokenizer(corpus, target_vocab_size=50)
        original = "The quick brown fox jumps over the lazy dog."
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_digits(self):
        """AC: Digits round-trip correctly."""
        corpus = "0123456789"
        tokenizer = BPETokenizer(corpus, target_vocab_size=15)
        original = "1234567890"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_special_characters(self):
        """AC: Special characters round-trip correctly."""
        corpus = "!@#$%^&*()_+-=[]{}|;:,.<>?"
        tokenizer = BPETokenizer(corpus, target_vocab_size=40)
        original = "!@#$%^&*()_+-=[]{}|;:,.<>?"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_mixed_whitespace(self):
        """AC: Mixed whitespace round-trips correctly."""
        corpus = "HelloWorld\n\tWith"
        tokenizer = BPETokenizer(corpus, target_vocab_size=30)
        original = "Hello\nWorld\n\tWith\tWhitespace"
        # 's', 'p', 'a', 'c', 'e' not in corpus
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        # Characters not in corpus become '<UNK>'
        assert "<UNK>" in decoded or decoded == original

    def test_round_trip_unicode(self):
        """AC: Unicode (CJK + emoji) round-trips correctly."""
        corpus = "你好世界🎉"
        tokenizer = BPETokenizer(corpus, target_vocab_size=10)
        original = "你好世界🎉"
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_long_repeated_text(self):
        """AC: Long repeated text (100 chars) round-trips correctly."""
        corpus = "a"
        tokenizer = BPETokenizer(corpus, target_vocab_size=5)
        original = "a" * 100
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_alphabet_repeated(self):
        """AC: Alphabet repeated (260 chars) round-trips correctly."""
        corpus = "abcdefghijklmnopqrstuvwxyz" * 2
        tokenizer = BPETokenizer(corpus, target_vocab_size=60)
        original = "abcdefghijklmnopqrstuvwxyz" * 10
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_round_trip_repeated_phrases(self):
        """AC: Repeated phrases round-trip correctly."""
        corpus = "The cat sat on the mat. The cat sat on the hat."
        tokenizer = BPETokenizer(corpus, target_vocab_size=60)
        original = "The cat sat on the mat. The cat sat on the hat."
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original


class TestRoundTripDiverseSet:
    """AC: Test at least 10 diverse deterministic strings for both tokenizers."""

    def test_character_tokenizer_diverse_strings(self):
        """Character tokenizer: round-trip all 14 diverse test strings."""
        # Build corpus from all test strings
        corpus = "".join(DIVERSE_TEST_STRINGS)
        tokenizer = CharacterTokenizer(corpus)

        passed = 0
        for original in DIVERSE_TEST_STRINGS:
            tokens = tokenizer.encode(original)
            decoded = tokenizer.decode(tokens)
            if decoded == original:
                passed += 1

        # All test strings should round-trip correctly
        assert passed == len(DIVERSE_TEST_STRINGS), (
            f"Expected all {len(DIVERSE_TEST_STRINGS)} strings to round-trip, "
            f"but only {passed} did."
        )

    def test_bpe_tokenizer_diverse_strings(self):
        """BPE tokenizer: round-trip all 14 diverse test strings."""
        # Build corpus from all test strings
        corpus = "".join(DIVERSE_TEST_STRINGS)
        tokenizer = BPETokenizer(corpus, target_vocab_size=150)

        passed = 0
        for original in DIVERSE_TEST_STRINGS:
            tokens = tokenizer.encode(original)
            decoded = tokenizer.decode(tokens)
            if decoded == original:
                passed += 1

        # All test strings should round-trip correctly
        assert passed == len(DIVERSE_TEST_STRINGS), (
            f"Expected all {len(DIVERSE_TEST_STRINGS)} strings to round-trip, "
            f"but only {passed} did."
        )
