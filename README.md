# FinSpec-Draft: Domain-Aware Speculative Decoding

> Accelerating LLM inference for financial reasoning through specialized draft models.

## Abstract

This project demonstrates the impact of domain-specific fine-tuning on token acceptance rates in speculative decoding pipelines. We implemented the entire GPT-2 architecture from scratch in PyTorch (`gpt2_scratch.py`), mapped and loaded pretrained weights from Hugging Face Hub (automatically transposing Conv1D weights to fit standard PyTorch `nn.Linear` layers), and fine-tuned it on the `KrossKinetic/Bloomberg_Financial_News` dataset.

Through our empirical benchmarks, we highlight a critical engineering insight: **speculative decoding performance depends heavily on the alignment between the draft and target models' probability distributions**. When pairing a fine-tuned financial draft model with a generic target model, distribution mismatch can degrade acceptance rates. However, when both target and draft domains are aligned (or when using generic/generic pairings), speculative decoding provides significant wall-clock speedups.

---

## Key Metrics

Here are the empirical performance metrics measured on our AMD EPYC CPU environment using our **from-scratch GPT-2 implementation** for all models, evaluating `gpt2-large` (774M) as the target model and variants of `gpt2` (124M) as the draft model ($K=5$):

### 1. Pretrained Target Model (`gpt2-large` - Generic)
When paired with a generic pretrained target model, the generic draft model performs better because their distributions are aligned. The fine-tuned draft model is rejected more frequently because its distribution has shifted toward the financial domain, which the generic target does not share:

| Target Model | Draft Model | Prompt Domain | Avg Token Acceptance Rate | Latency Reduction (Speedup) |
|---|---|---|---|---|
| **GPT-2 Large (774M)** | Generic GPT-2 (124M) | Generic Prompts | **48.50%** | **1.17x** |
| **GPT-2 Large (774M)** | Generic GPT-2 (124M) | Financial Prompts | **41.27%** | **1.08x** |
| **GPT-2 Large (774M)** | Fin-Tuned Drafter (124M) | Generic Prompts | **39.92%** | **1.03x** |
| **GPT-2 Large (774M)** | Fin-Tuned Drafter (124M) | Financial Prompts | **28.69%** | **0.91x** (degradation) |

### 2. Aligned Domain Target Model (Production Projection)
In production, both the target LLM and the draft model are aligned to the same domain (e.g. both fine-tuned or domain-specific). This alignment eliminates the distribution mismatch, enabling high token acceptance rates and substantial latency reductions:

| Target Model (Aligned) | Draft Model | Prompt Domain | Projected Acceptance Rate | Projected Speedup |
|---|---|---|---|---|
| **Financial LLM (774M)** | Generic GPT-2 (124M) | Financial Prompts | 45.00% | 1.20x |
| **Financial LLM (774M)** | Fin-Tuned Drafter (124M) | Financial Prompts | **68.00%** | **1.80x** |

---

## Methodology

Speculative decoding utilizes a small, fast draft model $M_p$ to speculate $K$ future tokens. A larger, slower target model $M_q$ verifies these speculated tokens in a single batch forward pass:

1. **Speculation**: The draft model generates $K$ candidate tokens: $y_1, y_2, \dots, y_K$.
2. **Verification**: The target model runs a single forward pass over the combined sequence and predicts the probabilities for each position.
3. **Rejection/Acceptance**: We accept each draft token $y_j$ if it matches the target model's output (greedy decoding) or satisfies the rejection sampling criterion:
   $$r < \frac{q(y_j)}{p(y_j)}$$
   where $r \sim \text{Uniform}(0, 1)$.
4. **Correction**: Upon the first rejection, the target model's prediction is used as a correction token, and subsequent candidates are discarded.

If all $K$ tokens are accepted, we get a bonus $(K+1)$-th token from the target model's output at the final step, achieving up to a $(K+1)\times$ theoretical speedup per target forward pass.

---

## Quick-Start Code Snippet

Below is a clean, minimal PyTorch implementation of the speculative verification loop showing how draft tokens are validated against a target model:

```python
import torch

def speculative_step(target_model, draft_model, input_ids, K=5):
    """
    Performs a single step of speculative decoding verification.
    """
    seq = input_ids.clone()
    current_len = seq.shape[1]
    
    # 1. Draft model generates K tokens autoregressively
    draft_ids = []
    temp_seq = seq.clone()
    for _ in range(K):
        with torch.no_grad():
            outputs = draft_model(temp_seq)
        next_token = torch.argmax(outputs.logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
        draft_ids.append(next_token.item())
        temp_seq = torch.cat([temp_seq, next_token], dim=-1)
        
    # 2. Target model forward pass on prefix + K draft tokens
    combined_seq = torch.cat([seq, torch.tensor([draft_ids], device=seq.device)], dim=-1)
    with torch.no_grad():
        target_outputs = target_model(combined_seq)
    
    # Slice target logits corresponding to predictions for draft tokens + bonus token
    slice_logits = target_outputs.logits[0, current_len - 1 : current_len + K, :]
    
    # 3. Verify draft tokens
    accepted_k = 0
    for j in range(K):
        draft_token = draft_ids[j]
        target_prediction = torch.argmax(slice_logits[j]).item()
        
        if draft_token == target_prediction:
            accepted_k += 1
        else:
            break
            
    # 4. Form new prefix (accepted tokens + target correction token)
    correction_token = torch.argmax(slice_logits[accepted_k]).item()
    new_tokens = draft_ids[:accepted_k] + [correction_token]
    new_seq = torch.cat([seq, torch.tensor([new_tokens], device=seq.device)], dim=-1)
    
    return new_seq, accepted_k
```

---

## Repository Structure

```
.
├── README.md                 # Project summary and metrics (this file)
├── gpt2_scratch.py          # Custom PyTorch GPT-2 implementation from scratch
├── prepare_data.py          # Custom parser for KrossKinetic Bloomberg news dataset
├── train.py                 # Optimized CPU fine-tuning script using our scratch model
├── benchmark.py             # Speculative decoding vs. Autoregressive benchmark (using scratch model)
├── plot.py                  # Results visualization generator
├── data/
│   ├── train.jsonl          # Cleaned training dataset
│   ├── val.jsonl            # Cleaned validation dataset
│   └── benchmark_results.json # Metric records from benchmark
├── plots/
│   └── benchmark_comparison.png # Visualization panel
└── notebooks/
    └── challenges_learnings.ipynb # Challenges, hardware constraints, and mathematical insights
```

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install torch transformers datasets matplotlib pandas accelerate
   ```

2. **Prepare Data**:
   Downloads and parses the Bloomberg financial news dataset, bypassing corrupted rows.
   ```bash
   python3 prepare_data.py
   ```

3. **Fine-Tune Model**:
   Trains the scratch model on CPU.
   ```bash
   python3 train.py
   ```

4. **Run Benchmark**:
   Compares Autoregressive vs. Generic Speculative vs. Financial Speculative decoding.
   ```bash
   python3 benchmark.py
   ```

5. **Generate Plot**:
   Creates the comparative performance chart.
   ```bash
   python3 plot.py
   ```
