"""
Compare character-level and BPE tokenization.

Demonstrates vocabulary size, token sequence length, and compression ratio.
"""

import argparse
import sys
from pathlib import Path

# Add src to path so examples can import tinyllm
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer import BPETokenizer, CharacterTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare character-level and BPE tokenizers"
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="Path to training corpus file (optional, defaults to demo text)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="The quick brown fox jumps over the lazy dog.",
        help="Text to tokenize (default: pangram)",
    )
    parser.add_argument(
        "--bpe-vocab-size",
        type=int,
        default=100,
        help="Target BPE vocabulary size (default: 100)",
    )

    args = parser.parse_args()

    # Load corpus
    if args.corpus:
        with open(args.corpus, "r", encoding="utf-8") as f:
            corpus = f.read()
        print(f"Loaded corpus from {args.corpus} ({len(corpus)} chars)\n")
    else:
        # Use demo corpus
        corpus = (
            "the quick brown fox jumps over the lazy dog. "
            "the five boxing wizards jump quickly. "
            "pack my box with five dozen liquor jugs. "
        ) * 10
        print(f"Using demo corpus ({len(corpus)} chars)\n")

    # Train tokenizers
    print("Training tokenizers...")
    char_tokenizer = CharacterTokenizer(corpus)
    bpe_tokenizer = BPETokenizer(corpus, args.bpe_vocab_size)
    print("Done.\n")

    # Encode sample text
    text = args.text
    char_tokens = char_tokenizer.encode(text)
    bpe_tokens = bpe_tokenizer.encode(text)

    # Report results
    print("=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(f'\nInput text: "{text}"')
    print(f"Input length: {len(text)} characters\n")

    print("-" * 70)
    print("CHARACTER-LEVEL TOKENIZER")
    print("-" * 70)
    print(f"Vocabulary size:      {char_tokenizer.get_vocab_size()}")
    print(f"Token sequence length: {len(char_tokens)}")
    print(f"Tokens per character:  {len(char_tokens) / len(text):.3f}")
    print(f'Token IDs: {char_tokens[:20]}{"..." if len(char_tokens) > 20 else ""}')

    print("\n" + "-" * 70)
    print("BPE TOKENIZER")
    print("-" * 70)
    print(f"Vocabulary size:       {bpe_tokenizer.get_vocab_size()}")
    print(f"Token sequence length: {len(bpe_tokens)}")
    print(f"Tokens per character:  {len(bpe_tokens) / len(text):.3f}")
    print(f"Number of merges:      {len(bpe_tokenizer.get_merges())}")
    print(f'Token IDs: {bpe_tokens[:20]}{"..." if len(bpe_tokens) > 20 else ""}')

    print("\n" + "-" * 70)
    print("COMPRESSION")
    print("-" * 70)
    compression = (len(char_tokens) - len(bpe_tokens)) / len(char_tokens) * 100
    print(f"BPE reduces sequence length by {compression:.1f}%")
    print(f"({len(char_tokens)} -> {len(bpe_tokens)} tokens)")

    # Verify round-trip
    print("\n" + "-" * 70)
    print("ROUND-TRIP VERIFICATION")
    print("-" * 70)
    char_decoded = char_tokenizer.decode(char_tokens)
    bpe_decoded = bpe_tokenizer.decode(bpe_tokens)

    char_ok = char_decoded == text
    bpe_ok = bpe_decoded == text

    print(f'Character tokenizer: {"✓ PASS" if char_ok else "✗ FAIL"}')
    print(f'BPE tokenizer:       {"✓ PASS" if bpe_ok else "✗ FAIL"}')

    if not (char_ok and bpe_ok):
        print("\nWARNING: Round-trip verification failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
