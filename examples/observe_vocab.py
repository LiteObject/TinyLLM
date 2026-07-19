"""
Inspect tokenizer vocabulary and trace encoding steps.

Educational tool for observing how tokenizers work.
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path so examples can import tinyllm
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tinyllm.tokenizer import BPETokenizer, CharacterTokenizer


def display_character_vocab(tokenizer: CharacterTokenizer) -> None:
    """Display character tokenizer vocabulary."""
    vocab = tokenizer.get_vocab()

    print("=" * 70)
    print("CHARACTER TOKENIZER VOCABULARY")
    print("=" * 70)
    print(f"Vocabulary size: {len(vocab)}\n")

    # Sort by ID for display
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])

    print("Token ID | Character | Repr")
    print("-" * 70)
    for token, token_id in sorted_vocab[:50]:  # Show first 50
        repr_str = repr(token)
        print(f"{token_id:8d} | {token:9s} | {repr_str}")

    if len(sorted_vocab) > 50:
        print(f"... ({len(sorted_vocab) - 50} more tokens)")


def display_bpe_vocab(tokenizer: BPETokenizer) -> None:
    """Display BPE tokenizer vocabulary and merge rules."""
    vocab = tokenizer.get_vocab()
    merges = tokenizer.get_merges()

    print("=" * 70)
    print("BPE TOKENIZER VOCABULARY")
    print("=" * 70)
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}\n")

    # Sort by ID for display
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])

    print("Token ID | Token      | Repr")
    print("-" * 70)
    for token, token_id in sorted_vocab[:50]:  # Show first 50
        repr_str = repr(token)
        truncated = token[:8] + "..." if len(token) > 8 else token
        print(f"{token_id:8d} | {truncated:10s} | {repr_str}")

    if len(sorted_vocab) > 50:
        print(f"... ({len(sorted_vocab) - 50} more tokens)")

    print("\n" + "=" * 70)
    print("LEARNED MERGE RULES")
    print("=" * 70)
    print(f"Showing first 20 of {len(merges)} merges:\n")

    print("Merge # | Token A  | Token B  | Result")
    print("-" * 70)
    for idx, (token_a, token_b) in enumerate(merges[:20]):
        result = token_a + token_b
        print(f"{idx:7d} | {repr(token_a):8s} | {repr(token_b):8s} | {repr(result)}")

    if len(merges) > 20:
        print(f"... ({len(merges) - 20} more merges)")


def trace_bpe_encoding(tokenizer: BPETokenizer, text: str) -> None:
    """Trace BPE encoding step by step."""
    trace = tokenizer.trace_encoding(text)

    print("\n" + "=" * 70)
    print("BPE ENCODING TRACE")
    print("=" * 70)
    print(f'Input text: "{text}"\n')

    for merge_idx, tokens in trace:
        if merge_idx == -1:
            print("Initial (character-level):")
        else:
            merge_rule = tokenizer.get_merges()[merge_idx]
            print(
                f"\nAfter merge #{merge_idx}: {repr(merge_rule[0])} + {repr(merge_rule[1])}"
            )

        # Show tokens
        token_display = " ".join(repr(t) for t in tokens[:20])
        if len(tokens) > 20:
            token_display += " ..."
        print(f"  Tokens ({len(tokens)}): {token_display}")

    # Show final token IDs
    final_ids = tokenizer.encode(text)
    print(f"\nFinal token IDs: {final_ids}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect tokenizer vocabulary and trace encoding"
    )
    parser.add_argument(
        "tokenizer_type",
        choices=["char", "bpe"],
        help="Tokenizer type to inspect",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="Path to training corpus file (optional, defaults to demo text)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Hello, world!",
        help='Text to trace encoding (default: "Hello, world!")',
    )
    parser.add_argument(
        "--bpe-vocab-size",
        type=int,
        default=100,
        help="Target BPE vocabulary size (default: 100)",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        help="Export vocabulary to JSON file",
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

    # Train tokenizer
    if args.tokenizer_type == "char":
        print("Training character tokenizer...")
        tokenizer = CharacterTokenizer(corpus)
        print("Done.\n")
        display_character_vocab(tokenizer)

        # Show encoding example
        print("\n" + "=" * 70)
        print("ENCODING EXAMPLE")
        print("=" * 70)
        print(f'Input: "{args.text}"')
        tokens = tokenizer.encode(args.text)
        print(f"Token IDs: {tokens}")
        decoded = tokenizer.decode(tokens)
        print(f'Decoded: "{decoded}"')
        print(f'Round-trip: {"✓ PASS" if decoded == args.text else "✗ FAIL"}')

    else:  # bpe
        print("Training BPE tokenizer...")
        tokenizer = BPETokenizer(corpus, args.bpe_vocab_size)
        print("Done.\n")
        display_bpe_vocab(tokenizer)
        trace_bpe_encoding(tokenizer, args.text)

    # Export vocabulary if requested
    if args.export_json:
        vocab = tokenizer.get_vocab()
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)
        print(f"\nVocabulary exported to {args.export_json}")


if __name__ == "__main__":
    main()
