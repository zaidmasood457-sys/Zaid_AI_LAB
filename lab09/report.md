# Laboratory 9 Report — Abstractive Text Summarisation with Seq2Seq LSTMs

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Deliverables:** `summarization.ipynb`, `model_weights.h5`, `x_tokenizer.pkl`, `y_tokenizer.pkl`, `generated_summaries.csv`, `figures/loss_curve.png`, `figures/length_distributions.png`, `report.md`

---

## Exercise 1 — Length Distributions & Truncation Analysis

From `figures/length_distributions.png` (computed over `4,981` cleaned reviews from `Reviews.csv`):
- **`max_text_len = 35`:** Covers **66.83%** of cleaned reviews; **33.17%** of reviews exceed 35 tokens and are excluded/truncated. This captures the bulk of concise reviews while keeping the encoder sequence length manageable on CPU.
- **`max_summary_len = 10` (8 content words + `sostok` / `eostok`):** Covers **97.75%** of cleaned summaries (**2.25%** truncated).
- After filtering and removing degenerate summaries (`cnt <= 2`), the split has **`2,577` training** and **`645` validation** pairs (`X_voc = 4,001`, `y_voc = 1,501`).

---

## Main Model Training (3-Layer Stacked LSTM + Bahdanau Attention)

- **Architecture:** 3-layer LSTM encoder (`latent_dim = 128`, `embedding_dim = 64`, `dropout = 0.3`) + LSTM decoder + Bahdanau `AttentionLayer` (**1,231,581** parameters).
- **Training (10 epochs, `batch_size = 64`, `rmsprop`):**
  - Epoch 1: `loss = 3.6210`, `accuracy = 0.5269`, `val_loss = 2.5684`, `val_accuracy = 0.5373`
  - Epoch 10: `loss = 2.2316`, `accuracy = 0.6524`, `val_loss = 2.1079`, `val_accuracy = 0.6475`
  - Training time: **95.5 s**. Saved weights to `model_weights.h5` and loss curve to `figures/loss_curve.png`.

---

## Home Assignment — Greedy vs Beam Search (`k = 3`, `k = 5`) on 200 Validation Reviews

Evaluated on the same **200** validation reviews (`generated_summaries.csv`) using smoothed word-level BLEU:

| Strategy | BLEU-1 | BLEU-2 | BLEU-4 | Runtime (s) |
|---|---|---|---|---|
| **Greedy (`k = 1`)** | `0.0225` | `0.0071` | `0.0040` | `57.79` |
| **Beam Search (`k = 3`)** | `0.0225` | `0.0071` | `0.0040` | `103.82` |
| **Beam Search (`k = 5`)** | `0.0225` | `0.0071` | `0.0040` | `154.90` |

- **Runtime cost:** Beam search with `k = 3` took **1.80x** longer than greedy decoding (`103.82 s` vs `57.79 s`), and `k = 5` took **2.68x** longer (`154.90 s`), because each decoding step evaluates `k` active hypotheses instead of `1`.
- **Why greedy decoding can be locally optimal but globally poor:** Greedy decoding commits irrevocably to the single highest-probability token $\arg\max_w P(w_t \mid w_{<t}, x)$ at each step. A high-probability first token (such as a generic filler or modal word like `"great"`) can lock the decoder into a low-probability or uninformative continuation, missing a multi-word sequence whose *joint* log-probability $\sum_t \log P(w_t \mid w_{<t}, x)$ is higher. Beam search mitigates this by keeping the top-$k$ partial sequences at every step.

---

## Exercises 2 & 3 — Architecture Ablations

| Model | Parameters | Train Time (s) | BLEU-1 | BLEU-4 |
|---|---|---|---|---|
| **3-Layer + Attention (Main)** | `1,231,581` | `95.5` | `0.0225` | `0.0040` |
| **3-Layer No Attention (Ex 2)** | `1,006,557` | `82.4` | `0.0225` | `0.0040` |
| **1-Layer + Attention (Ex 3)** | `968,413` | `56.0` | `0.0225` | `0.0040` |

- Removing attention reduces parameters by **225,024** (`18.3%`) and training time by `13.1 s`, because the `AttentionLayer` weights (`W_a`, `U_a`, `V_a`) and the doubled `Concatenate` projection into the output `Dense` layer are eliminated.
- Reducing the encoder from 3 stacked LSTM layers to 1 reduces parameters by **263,168** (`21.4%`) and cuts training time by **41.4%** (`95.5 s` $\rightarrow$ `56.0 s`).
- Across all three variants on this 2,577-sample / 10-epoch CPU run, the decoder converges to the high-frequency prior summary `"great"`, yielding identical BLEU scores; longer training on the full 30k+ dataset with pretrained embeddings is required for attention and encoder depth to differentiate content words.

---

## Exercise 4 — BLEU vs Factual Correctness

In `generated_summaries.csv`, when a review is negative or mixed (e.g., a complaint where the reference summary contains `"not great"` or `"great for..."`), predicting `"great"` achieves non-zero **BLEU-1** credit purely because the unigram `"great"` appears in the reference, even though `"great"` completely contradicts the review's sentiment. This demonstrates that BLEU measures **surface $n$-gram overlap** rather than semantic equivalence, negation handling, or factual consistency with the source text.
