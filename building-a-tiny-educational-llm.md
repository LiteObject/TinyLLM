# Building a Tiny Educational LLM on a Desktop

> **Objective:** Build the smallest, simplest possible decoder-only LLM on a
> desktop, from scratch, for the sole purpose of *learning* how modern LLMs work.
> The goal is **not** a useful model — it is to implement nearly every important
> concept yourself instead of treating the model as a black box.

This document is a build roadmap. It merges a phased plan with a set of
corrections and additions (marked **Feedback**) that address ordering, training
mechanics, and concrete reference implementations.

---

## Guiding principle

**Do not build a useful LLM. Build a tiny educational one.**

Aim for a model with roughly **1–5 million parameters** that trains in minutes to
a few hours on a desktop GPU (longer, but still feasible, on CPU). Every design
choice should favor *clarity and observability* over performance.

> **Feedback — how this plan differs from a naive first draft**
> 1. **Reordered the attention phases.** You must understand self-attention and
>    causal masking *before* you assemble a full Transformer block, not after.
> 2. **Added the training mechanics** that beginners actually get stuck on:
>    input/target batching, optimizer + hyperparameters, train/val split,
>    overfitting, and perplexity.
> 3. **Named concrete anchors** (nanoGPT, micrograd, the original paper) so you
>    have proven minimal implementations to check yourself against.

---

## The build, phase by phase

### Phase 1 — Tokenizer

Start with a tiny corpus (a few megabytes is plenty).

Implement, in order of increasing sophistication:

- Character-level tokenizer (start here — it's trivial and lets you train
  end-to-end on day one)
- Byte Pair Encoding (BPE): vocabulary creation, encoding, decoding

**You will learn:** why tokenization exists, how vocabulary size trades off
against sequence length, how unknown tokens are handled, and how BPE compresses
text.

---

### Phase 2 — Embeddings

Convert each token id into a vector.

Implement:

- Token embedding lookup table
- Positional embeddings

**You will learn:** why vectors can represent meaning, and why word order must be
injected explicitly (attention itself is permutation-invariant).

> **Feedback — positional embeddings**
> Start with **learned absolute** positional embeddings (simplest). Once it works,
> read about **RoPE (Rotary Position Embeddings)**, which is what Llama, Mistral,
> Qwen, and most modern models actually use. Swapping learned → RoPE later is a
> great way to bridge from "toy GPT" to "real architectures."

---

### Phase 3 — Self-attention (single head)

Spend extra time here — this is where the "magic" lives.

Implement the scaled dot-product attention for a single head:

```
Q = X·Wq
K = X·Wk
V = X·Wv

scores    = (Q·Kᵀ) / √d_k
weights   = softmax(scores)      # applied row-wise over the last dim
output    = weights · V
```

In math:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Then **visualize**: dump the attention weight matrix and render it as a heatmap.
Seeing which tokens attend to which is the moment attention "clicks."

---

### Phase 4 — Causal masking

Add the causal (look-ahead) mask so a position can only attend to itself and
earlier positions.

Without it, predicting the next token in:

```
The cat sat on the _____
```

lets the model "peek" at the answer. The mask sets future positions to $-\infty$
**before** the softmax so they receive zero weight:

```python
# scores: (T, T)
mask = torch.tril(torch.ones(T, T))          # lower-triangular of 1s
scores = scores.masked_fill(mask == 0, float('-inf'))
weights = torch.softmax(scores, dim=-1)
```

**You will learn:** why decoder-only LLMs are trained on next-token prediction and
how masking makes that possible in a single parallel forward pass.

---

### Phase 5 — Multi-head attention

Run several attention heads in parallel on lower-dimensional projections, then
concatenate and project back.

**You will learn:** why multiple heads let the model attend to different kinds of
relationships (syntax, position, coreference) simultaneously.

---

### Phase 6 — Assemble one Transformer block

Now combine the pieces into a full decoder block:

- Multi-head causal self-attention (Phases 3–5)
- Feed-forward network (two linear layers with a non-linearity)
- **Layer normalization** (pre-norm is simplest and most stable)
- **Residual connections** around both sub-layers

```
x = x + attention(layernorm(x))
x = x + feedforward(layernorm(x))
```

**You will learn:** why residuals enable deep networks to train, and why
normalization keeps activations well-scaled.

---

### Phase 7 — Forward pass

Stack a few blocks and wire up the full pipeline:

```
Input tokens
   ↓
Token embedding + Positional embedding
   ↓
Transformer block × N
   ↓
Final LayerNorm
   ↓
Linear projection to vocabulary  (the "LM head")
   ↓
Softmax
   ↓
Probability distribution over next token
```

Print the **shape of every intermediate tensor**. Confirm you understand each
transformation before moving on.

> **Feedback — weight tying**
> Tie the input embedding matrix and the output LM-head projection (they share
> weights). It's a standard trick, reduces parameters, and often improves a tiny
> model. Implementing it teaches you that the embedding table and the output
> projection are duals of each other.

---

### Phase 8 — Loss

Implement (or at least fully understand) **cross-entropy loss** over the next-token
distribution.

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta\big(x_{i+1} \mid x_{\le i}\big)
$$

**You will learn:** how the training signal is defined and why minimizing
cross-entropy is equivalent to maximizing the likelihood of the data.

---

### Phase 9 — Backpropagation

Let PyTorch's autograd compute gradients first. Then, to build real intuition:

- Inspect and print gradients on specific parameters
- Watch how weights change across steps

> **Feedback — the best backprop deepening**
> Before fully trusting autograd, build **micrograd** (Karpathy's ~100-line scalar
> autograd engine). Implementing a tiny reverse-mode automatic differentiation
> engine from scratch is the single clearest way to understand what
> `loss.backward()` is actually doing. You do **not** need to derive the
> Transformer's gradients by hand.

---

### Phase 10 — The training loop (mechanics)

> **Feedback — this is the part most beginners underestimate.** The architecture
> is only half the project; getting data batching and the optimizer right is the
> other half.

**Data batching — the shift trick.** Next-token prediction is created by shifting
the sequence by one:

```python
# data: a long 1-D tensor of token ids
ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([data[i     : i + block_size]     for i in ix])  # inputs
y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])  # targets
```

**Skeleton loop:**

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step in range(max_steps):
    xb, yb = get_batch("train")
    logits = model(xb)
    loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
    optimizer.step()
```

Concepts to learn here:

- **Optimizer:** AdamW, learning rate, weight decay
- **Gradient clipping** to keep training stable
- **Batch size / block (context) size** trade-offs
- (Optional) learning-rate **warmup + decay** schedule

**Train/validation split and overfitting.** With a tiny corpus the model will
memorize almost instantly. Hold out a validation set and log both losses:

- Train loss falling while **validation loss rises** is textbook overfitting —
  and watching it happen live is one of the most instructive moments in the
  whole project.
- Track **perplexity** ($\text{ppl} = e^{\mathcal{L}}$) as the human-readable
  cousin of cross-entropy.

Good corpora to start with: **TinyStories**, **Shakespeare (char-level)**,
*Alice in Wonderland*, or a few thousand lines of source code.

---

### Phase 11 — Text generation

Implement each decoding strategy and compare outputs on the same prompt:

- Greedy decoding
- Temperature scaling
- Top-k sampling
- Top-p (nucleus) sampling

**You will learn:** how the same trained model produces very different text
depending purely on the sampling strategy.

---

### Phase 12 — KV cache

Add a key/value cache to the attention layers for autoregressive generation.

**You will learn:** why inference is wastefully re-computing past keys/values
without it, and why the KV cache is *the* reason production inference is fast (and
why it dominates memory usage at long context).

---

### Phase 13 — Scaling experiments

With everything working, sweep the knobs and plot the effect on validation loss:

- More layers
- More heads
- Larger embedding dimension
- Larger vocabulary
- Longer context window

**You will learn, empirically,** why bigger models perform better and why they
cost dramatically more compute and memory.

---

## Intentionally left out (until the fundamentals are solid)

These solve *engineering* challenges; they do not explain the core architecture.
Add them only after everything above makes sense:

- Mixture of Experts (MoE)
- Flash Attention
- Quantization
- LoRA / PEFT
- RLHF / DPO
- Speculative decoding
- Distributed, pipeline, and tensor parallelism

---

## Recommended technology stack

- **Python**
- **PyTorch** (autograd + tensors)
- **NumPy** (for from-scratch pieces and sanity checks)
- **Matplotlib** (attention heatmaps, loss curves, embedding plots)
- **Jupyter Notebook** (interactive, cell-by-cell exploration)

Avoid high-level libraries like Hugging Face `transformers` until you've built
the fundamentals yourself.

---

## End goal — the deliverable

A compact project (**~1,000–2,000 lines**, comfortably) that can:

- Read a text file
- Build a tokenizer (char + BPE)
- Train a tiny Transformer with a proper train/val loop
- Generate text with multiple decoding strategies
- Visualize attention (heatmaps)
- Show embeddings
- Plot training/validation loss and perplexity
- Demonstrate the KV cache speedup
- Compare decoding methods side by side

> **Feedback — is 1,000–2,000 LOC realistic?** Yes, and it's even generous. For
> reference, nanoGPT's *model* file is only ~300 lines. Your extra budget goes to
> the BPE tokenizer, visualizations, and notebooks — exactly the parts that make
> this an educational project rather than just a model.

---

## Reference anchors (check yourself against these)

- **nanoGPT** and **minGPT** — Andrej Karpathy's minimal, readable GPT
  implementations; the canonical target for this exact project.
- **"Let's build GPT: from scratch, in code, spelled out"** — Karpathy's
  walkthrough video that builds a char-level GPT step by step.
- **micrograd** — Karpathy's ~100-line scalar autograd engine, for truly
  understanding backpropagation.
- **"Attention Is All You Need"** (Vaswani et al., 2017) — the original
  Transformer paper.

---

## Suggested self-check milestones

| Milestone | You understand it when... |
| --- | --- |
| Tokenizer | You can encode → decode round-trip losslessly and explain vocab-size trade-offs. |
| Attention | You can read an attention heatmap and explain what each head attends to. |
| Masking | You can articulate why removing the mask lets the model cheat. |
| Training | You can point to the exact step where validation loss starts diverging. |
| Generation | You can predict how raising temperature will change the output. |
| KV cache | You can measure and explain the tokens/sec speedup. |

---

## Where to go next

Once this is built and understood, modern decoder-only models — **Llama, Gemma,
Mistral, Qwen, DeepSeek** — become far easier to read, because they are all this
same core architecture plus targeted optimizations (RoPE, RMSNorm, SwiGLU, GQA,
MoE, and so on).
