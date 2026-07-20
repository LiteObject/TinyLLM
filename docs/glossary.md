# TinyLLM glossary

Use this glossary with [README.md](../README.md), the [learning roadmap](../building-a-tiny-educational-llm.md), and the [project specification](spec.md). It follows the repository's learning order from text, to token IDs, to vectors, to attention.

**Status legend:** `Current implementation` means the repository represents the concept now. `Current implementation; unmasked/all-to-all` identifies the Phase 3 attention default. `Current implementation; Phase 4 validation pending` means the opt-in causal path exists, but executable Phase 4 validation is still outstanding. `Current representation; training deferred` means the data structure is present but the learning/update step is not. `Deferred (roadmap Phase N)` entries are orientation only. `Project foundation; full implementation deferred` describes the model goal rather than a finished pipeline.

## Project foundations

### Decoder-only model
**Status:** Project foundation; full implementation deferred

A decoder-only model predicts from the available prefix. Here, `decoder` means the left-to-right Transformer-style part that turns earlier token representations into a next-token distribution; there is no separate input sequence to encode. TinyLLM is building toward this goal. Its attention API has an opt-in causal path through `causal=True`, while the full trained and generative model remains deferred.

**See:** [README.md](../README.md), [attention implementation](../src/tinyllm/attention.py), [learning roadmap](../building-a-tiny-educational-llm.md)

### Language model (LM)
**Status:** Project foundation; full implementation deferred

A language model assigns a likelihood to possible next tokens given earlier tokens. TinyLLM's current components prepare the information such a model will eventually use, but they do not yet train or generate text.

**See:** [learning roadmap](../building-a-tiny-educational-llm.md)

### Token
**Status:** Current implementation

A token is one input unit handled by a tokenizer. In TinyLLM it can be one Unicode character or a larger subword created by Byte Pair Encoding (BPE), such as a frequently repeated character sequence.

**See:** [tokenizer interface](../src/tinyllm/tokenizer/base.py), [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Token ID (identifier)
**Status:** Current implementation

A token ID is the integer used to refer to a token in a sequence and in later lookup tables. TinyLLM reserves ID `0` for `<UNK>` and assigns the remaining IDs from the tokenizer vocabulary.

**See:** [vocabulary utilities](../src/tinyllm/tokenizer/vocab.py)

### Vocabulary
**Status:** Current implementation

A vocabulary maps token strings to integer IDs and provides the reverse mapping for decoding. Character and BPE tokenizers expose their vocabularies for inspection.

**See:** [vocabulary utilities](../src/tinyllm/tokenizer/vocab.py), [vocabulary observation example](../examples/observe_vocab.py)

### Tokenizer and tokenization
**Status:** Current implementation

A tokenizer converts text into tokens or token IDs; tokenization is that conversion process. TinyLLM keeps the shared `encode`, `decode`, and vocabulary contract in one base interface, with character and BPE implementations behind it.

**See:** [tokenizer interface](../src/tinyllm/tokenizer/base.py), [character tokenizer](../src/tinyllm/tokenizer/character.py), [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Corpus
**Status:** Current implementation

A corpus is the text used to build or train a tokenizer. TinyLLM builds character vocabularies and BPE merge rules from the supplied corpus before encoding sample text.

**See:** [character tokenizer](../src/tinyllm/tokenizer/character.py), [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Encode
**Status:** Current implementation

To encode is to turn text into a sequence of token IDs. For example, `CharacterTokenizer.encode` looks up one ID for each input character, while BPE encoding applies its learned merges first.

**See:** [character tokenizer](../src/tinyllm/tokenizer/character.py), [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Decode
**Status:** Current implementation

To decode is to turn token IDs back into token text. TinyLLM validates IDs and joins the corresponding vocabulary entries; an invalid ID raises an error instead of being silently repaired.

**See:** [tokenizer interface](../src/tinyllm/tokenizer/base.py), [vocabulary utilities](../src/tinyllm/tokenizer/vocab.py)

### Round trip
**Status:** Current implementation

A round trip is `decode(encode(text))`. For text covered by a tokenizer's vocabulary, TinyLLM uses this check to confirm that encoding and decoding preserve the text; unknown input follows the explicit `<UNK>` rule below.

**See:** [tokenizer comparison example](../examples/compare_tokenizers.py), [vocabulary observation example](../examples/observe_vocab.py)

### Unknown token and `<UNK>`
**Status:** Current implementation

An unknown token represents input that is not in the learned vocabulary. TinyLLM writes the literal `<UNK>` token and ID `0` for an unknown character, so decoding that ID produces the literal string `<UNK>` rather than guessing the missing character.

**See:** [vocabulary utilities](../src/tinyllm/tokenizer/vocab.py), [character tokenizer](../src/tinyllm/tokenizer/character.py), [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Unicode code point
**Status:** Current implementation

A Unicode code point is the numeric identity of a Unicode character. TinyLLM iterates Python strings as characters, so its character tokenizer works with code points rather than first converting text into encoded bytes.

**See:** [character tokenizer](../src/tinyllm/tokenizer/character.py), [README.md](../README.md)

## Phase 1 - Tokenization

### Character-level tokenization
**Status:** Current implementation

Character-level tokenization starts with one token for each character in the input. TinyLLM's character tokenizer assigns IDs to the unique code points found in its corpus.

**See:** [character tokenizer](../src/tinyllm/tokenizer/character.py), [vocabulary observation example](../examples/observe_vocab.py)

### Subword token
**Status:** Current implementation

A subword token spans one or more characters but is smaller than a whole sentence or document. TinyLLM's BPE tokenizer creates subword tokens by joining frequent adjacent character tokens.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py), [tokenizer comparison example](../examples/compare_tokenizers.py)

### Byte Pair Encoding (BPE)
**Status:** Current implementation

Byte Pair Encoding (BPE) starts from character tokens, counts adjacent pairs, and repeatedly merges the selected pair into a new token. In TinyLLM this is a text-level educational implementation over Python characters, with inspectable merges and encoding traces.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py), [vocabulary observation example](../examples/observe_vocab.py)

### Base vocabulary
**Status:** Current implementation

The base vocabulary is the starting set before BPE adds merged tokens. TinyLLM's base contains `<UNK>` followed by the sorted unique characters from the corpus.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py), [vocabulary utilities](../src/tinyllm/tokenizer/vocab.py)

### Merge and merge rule
**Status:** Current implementation

A merge combines two adjacent tokens into one. A merge rule records the pair, such as token A plus token B, and TinyLLM exposes the learned pair list so the operation can be observed step by step.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py), [vocabulary observation example](../examples/observe_vocab.py)

### Merge order
**Status:** Current implementation

Merge order is the sequence in which BPE rules are learned and then applied. Applying TinyLLM's rules in that recorded order is what makes the same input follow the same tokenization path.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py)

### Deterministic behavior and tie-breaking
**Status:** Current implementation

Deterministic behavior means the same corpus and settings produce the same vocabulary, merges, and IDs. When BPE pairs have equal counts, TinyLLM chooses the lexicographically earliest pair so the merge order is not arbitrary.

**See:** [BPE tokenizer](../src/tinyllm/tokenizer/bpe.py), [project specification](spec.md)

### Sequence length
**Status:** Current implementation

Sequence length is the number of token IDs produced for an input. The comparison example shows how character and BPE tokenizers can give different lengths for the same text.

**See:** [tokenizer comparison example](../examples/compare_tokenizers.py)

### Tokens per character
**Status:** Current implementation

Tokens per character is the encoded sequence length divided by the input character count. A value below one indicates that BPE has combined some characters into larger tokens.

**See:** [tokenizer comparison example](../examples/compare_tokenizers.py)

### Compression
**Status:** Current implementation

Here, compression means reducing the number of tokens needed to represent the same text, not compressing a file. TinyLLM reports the percentage by which BPE reduces the character-token sequence.

**See:** [tokenizer comparison example](../examples/compare_tokenizers.py)

## Phase 2 - Embeddings

### Vector
**Status:** Current implementation

A vector is a row of numeric values. TinyLLM represents each token and position as a small Python list of floats so the intermediate values remain easy to inspect.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Embedding
**Status:** Current implementation

An embedding is a vector assigned to an item so later calculations can work with numbers. TinyLLM looks up a token vector and adds a vector for its position before attention reads the result.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Token embedding table
**Status:** Current implementation

The token embedding table has one vector row for each vocabulary ID. Looking up token ID `i` selects row `i`; the `EmbeddingLayer` then combines that row with a position row.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Learned absolute positional embedding
**Status:** Current representation; training deferred

A learned absolute positional embedding gives each fixed position its own vector, and "absolute" means position zero, one, two, and so on are distinct indexes. TinyLLM stores and exposes this table with seeded values, but it has no parameter-update or training operation yet.

**See:** [embedding implementation](../src/tinyllm/embeddings.py), [Phase 2 policy](spec.md#phase-2-policy-decisions)

### Position
**Status:** Current implementation

A position is the zero-based place of a token in one input sequence. TinyLLM uses that index to select a row from the absolute position table before adding it to the token row.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Context length
**Status:** Current implementation

Context length is the maximum number of positions an embedding layer can represent for one sequence. In TinyLLM it is configured as `max_context_length`, and longer input is rejected.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Dimension
**Status:** Current implementation

A dimension is the number of numeric values in each vector. TinyLLM calls the embedding width `embedding_dim`; every token and position row has that many values.

**See:** [embedding implementation](../src/tinyllm/embeddings.py)

### Seeded initialization
**Status:** Current implementation

Seeded initialization starts the tables from repeatable pseudo-random values. TinyLLM uses one local `random.Random(seed)` generator, fills token rows before position rows, and does not alter the process-wide random state.

**See:** [embedding implementation](../src/tinyllm/embeddings.py), [project specification](spec.md)

### Deterministic inspection
**Status:** Current implementation

Deterministic inspection means the same dimensions and seed expose the same table values, making an intermediate result easy to compare or explain. `EmbeddingLayer` provides table copies and individual lookups for that purpose.

**See:** [embedding implementation](../src/tinyllm/embeddings.py), [Phase 2 policy](spec.md#phase-2-policy-decisions), [README.md](../README.md)

## Phase 3 - Self-attention

### Self-attention
**Status:** Current implementation; unmasked/all-to-all

Self-attention lets every input position compare its representation with the other positions and mix their value information. TinyLLM currently implements one unmasked head over the embedding matrix produced by Phase 2.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Single head
**Status:** Current implementation; unmasked/all-to-all

A single head is one set of query, key, and value projections and one attention-weight calculation. TinyLLM exposes this as `SingleHeadSelfAttention` rather than combining several heads.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Query/key/value (Q/K/V)
**Status:** Current implementation; unmasked/all-to-all

Query/key/value (Q/K/V) are three views of each input row: a query describes what a position is looking for, a key describes what it can match, and a value carries the information to mix. TinyLLM creates them with separate `Wq`, `Wk`, and `Wv` projections.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Projection
**Status:** Current implementation; unmasked/all-to-all

A projection maps each embedding row into another width using a learned-style weight table. In the current educational code, the Q and K projections use `key_dim`, while the V projection uses `value_dim`.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Dot product
**Status:** Current implementation; unmasked/all-to-all

A dot product multiplies corresponding values from two rows and adds the products. TinyLLM uses the query-key dot product to measure how well a query matches each key.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Scaled dot-product score
**Status:** Current implementation; unmasked/all-to-all

A scaled dot-product score is a query-key dot product divided by the square root of the key dimension. This is the score matrix that TinyLLM calculates before converting rows into weights.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Softmax
**Status:** Current implementation; unmasked/all-to-all

Softmax turns each row of scores into non-negative weights whose row sums to one. TinyLLM shifts each row by its maximum score first so the calculation stays numerically stable.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Attention weights
**Status:** Current implementation; unmasked/all-to-all

Attention weights say how much each query position uses each key position. The observation example prints them as rows for queries and columns for keys, which makes future-position access visible.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

### Unmasked or all-to-all attention
**Status:** Current implementation; unmasked/all-to-all

Unmasked, or all-to-all, attention lets every query compare with every key, including keys at later positions. That is the deliberate Phase 3 default: calls that omit `causal` or pass `causal=False` do not hide future information.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py), [Phase 3 policy](spec.md#phase-3-policy-decisions)

### Causal/look-ahead masking
**Status:** Current implementation; Phase 4 validation pending

Causal, or look-ahead, masking prevents query position `t` from using keys after `t`, so it can use only itself and the earlier prefix. In TinyLLM the mask is opt-in per call: pass `causal=True` to `compute_attention_weights` or `forward` to give future keys exactly zero weight. Omitting the option or passing `causal=False` keeps the current Phase 3 unmasked/all-to-all default. The module and observation example exercise this path, but executable Phase 4 validation is still pending.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py), [roadmap Phase 4 - Causal masking](../building-a-tiny-educational-llm.md#phase-4--causal-masking), [Phase 4 requirement](spec.md#phase-4---causal--look-ahead-masking), [Phase 4 policy](spec.md#phase-4-policy-decisions)

### Attention output
**Status:** Current implementation; unmasked/all-to-all

The attention output is the weighted sum of value rows for each query position. TinyLLM's `forward` method returns one output row per input position, with width `value_dim`.

**See:** [attention implementation](../src/tinyllm/attention.py), [attention observation example](../examples/observe_attention.py)

## Roadmap signposts

These entries name the next ideas in the roadmap. They are brief orientation only and are not claims that the current repository implements training or generation.

### Next-token prediction
**Status:** Deferred (roadmap Phase 10)

Next-token prediction trains a model to use a prefix as input and target the token immediately after it. The roadmap connects this task to causal masking and the later training loop; TinyLLM has not implemented that loop.

**See:** [roadmap Phase 4 - Causal masking](../building-a-tiny-educational-llm.md#phase-4--causal-masking), [roadmap Phase 10 - The training loop (mechanics)](../building-a-tiny-educational-llm.md#phase-10--the-training-loop-mechanics)

### Autoregressive generation
**Status:** Deferred (roadmap Phase 11)

Autoregressive generation repeatedly predicts one token, appends it to the available sequence, and uses the longer sequence for the next prediction. It is the generation behavior a decoder-only model is meant to support.

**See:** [roadmap Phase 11 - Text generation](../building-a-tiny-educational-llm.md#phase-11--text-generation), [roadmap Phase 12 - KV cache](../building-a-tiny-educational-llm.md#phase-12--kv-cache)

### Transformer block
**Status:** Deferred (roadmap Phase 6)

A Transformer block is the reusable decoder unit that combines attention with a feed-forward network, normalization, and residual connections. TinyLLM currently has the attention calculation but not this combined block.

**See:** [roadmap Phase 6 - Assemble one Transformer block](../building-a-tiny-educational-llm.md#phase-6--assemble-one-transformer-block)

### Feed-forward network
**Status:** Deferred (roadmap Phase 6)

A feed-forward network is the per-position transformation planned after attention inside a Transformer block. The roadmap describes it as two linear layers with a non-linearity; TinyLLM has not added it.

**See:** [roadmap Phase 6 - Assemble one Transformer block](../building-a-tiny-educational-llm.md#phase-6--assemble-one-transformer-block)

### Residual connection
**Status:** Deferred (roadmap Phase 6)

A residual connection adds a block's input back to its transformed output. The roadmap uses this pattern around attention and the feed-forward network, but current TinyLLM has no full block to connect.

**See:** [roadmap Phase 6 - Assemble one Transformer block](../building-a-tiny-educational-llm.md#phase-6--assemble-one-transformer-block)

### Layer normalization
**Status:** Deferred (roadmap Phase 6)

Layer normalization is the planned step that keeps values in each position's representation well scaled inside a Transformer block. It is not part of the current embedding or attention modules.

**See:** [roadmap Phase 6 - Assemble one Transformer block](../building-a-tiny-educational-llm.md#phase-6--assemble-one-transformer-block)

### Logits
**Status:** Deferred (roadmap Phase 7)

Logits are the raw per-vocabulary scores produced before turning scores into next-token probabilities. The planned forward pass will create them near the end of the model; current TinyLLM produces attention scores, not vocabulary logits.

**See:** [roadmap Phase 7 - Forward pass](../building-a-tiny-educational-llm.md#phase-7--forward-pass)

### Language-model head (LM head)
**Status:** Deferred (roadmap Phase 7)

The language-model head (LM head) is the final projection from a model representation to one score for each vocabulary entry. It is planned for the forward pass and is not the same as the current Q/K/V projections.

**See:** [roadmap Phase 7 - Forward pass](../building-a-tiny-educational-llm.md#phase-7--forward-pass)

### Cross-entropy loss
**Status:** Deferred (roadmap Phase 8)

Cross-entropy loss measures how far the predicted next-token probabilities are from the observed target tokens. It will provide the training signal after a full forward pass exists.

**See:** [roadmap Phase 8 - Loss](../building-a-tiny-educational-llm.md#phase-8--loss)

### Backpropagation
**Status:** Deferred (roadmap Phase 9)

Backpropagation carries information about the loss backward through the model so its adjustable values can be changed. TinyLLM currently has no training parameters or gradient step.

**See:** [roadmap Phase 9 - Backpropagation](../building-a-tiny-educational-llm.md#phase-9--backpropagation)

### Optimizer
**Status:** Deferred (roadmap Phase 10)

An optimizer is the rule that uses calculated gradients to update model values. The roadmap places it in the training loop; current seeded tables and projections are inspectable but not updated.

**See:** [roadmap Phase 10 - The training loop (mechanics)](../building-a-tiny-educational-llm.md#phase-10--the-training-loop-mechanics)

### Train/validation split
**Status:** Deferred (roadmap Phase 10)

A train/validation split keeps some corpus text aside for checking behavior on data not used for updates. It is a later training practice, not part of the current tokenizer corpus setup.

**See:** [roadmap Phase 10 - The training loop (mechanics)](../building-a-tiny-educational-llm.md#phase-10--the-training-loop-mechanics)

### Overfitting
**Status:** Deferred (roadmap Phase 10)

Overfitting is when a trained model memorizes its training text while its held-out validation behavior gets worse. TinyLLM has no training loop yet, so it cannot currently measure this trade-off.

**See:** [roadmap Phase 10 - The training loop (mechanics)](../building-a-tiny-educational-llm.md#phase-10--the-training-loop-mechanics)

### Perplexity
**Status:** Deferred (roadmap Phase 10)

Perplexity is a readable score derived from cross-entropy loss that summarizes how surprised a trained model is by text. It is a later measurement for the training and validation loop.

**See:** [roadmap Phase 10 - The training loop (mechanics)](../building-a-tiny-educational-llm.md#phase-10--the-training-loop-mechanics)

### Greedy decoding
**Status:** Deferred (roadmap Phase 11)

Greedy decoding chooses the highest-scoring next token at every generation step. It is a simple baseline for generation, not the current tokenizer `decode` operation.

**See:** [roadmap Phase 11 - Text generation](../building-a-tiny-educational-llm.md#phase-11--text-generation)

### Temperature
**Status:** Deferred (roadmap Phase 11)

Temperature is a generation setting that makes the next-token distribution sharper or flatter before sampling. It belongs to the future generation path, not to the current attention softmax.

**See:** [roadmap Phase 11 - Text generation](../building-a-tiny-educational-llm.md#phase-11--text-generation)

### Top-k sampling
**Status:** Deferred (roadmap Phase 11)

Top-k sampling limits a generation choice to the `k` highest-scoring candidate tokens before sampling among them. TinyLLM does not yet have a vocabulary-score distribution to sample from.

**See:** [roadmap Phase 11 - Text generation](../building-a-tiny-educational-llm.md#phase-11--text-generation)

### Top-p sampling
**Status:** Deferred (roadmap Phase 11)

Top-p, or nucleus, sampling chooses from the smallest set of candidate tokens whose probabilities reach a chosen cumulative total. It is a later generation control, not part of current tokenization.

**See:** [roadmap Phase 11 - Text generation](../building-a-tiny-educational-llm.md#phase-11--text-generation)

### Key/value cache (KV cache)
**Status:** Deferred (roadmap Phase 12)

A key/value cache (KV cache) keeps earlier attention keys and values during autoregressive generation so they do not need to be recomputed at every step. Current TinyLLM computes one complete unmasked attention result and has no cache.

**See:** [roadmap Phase 12 - KV cache](../building-a-tiny-educational-llm.md#phase-12--kv-cache)

### Rotary Position Embedding (RoPE)
**Status:** Deferred (roadmap Phase 2)

Rotary Position Embedding (RoPE) is a later alternative to the current learned absolute position table. The roadmap uses it as a follow-up comparison; TinyLLM currently keeps the simpler seeded absolute representation.

**See:** [roadmap Phase 2 - Embeddings](../building-a-tiny-educational-llm.md#phase-2--embeddings), [embedding implementation](../src/tinyllm/embeddings.py)
