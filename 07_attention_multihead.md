# Attention Scores and Multi-Head Attention Math

## Simple terminology

1. Query (`Q`)
- "What this token is looking for."

2. Key (`K`)
- "What this token offers to be matched against."

3. Value (`V`)
- "The information content that will be mixed into output."

4. Attention score
- A raw relevance number between one token pair before softmax.
- Higher score means "pay more attention."

5. Attention weight
- Normalized relevance after softmax.
- Weights on a row sum to 1.

## What is an attention score?
For token `i` attending to token `j`, raw score is:
`score(i,j) = (q_i . k_j) / sqrt(d_k)`

In simple terms:
- dot product checks alignment between "what I need" (`q_i`) and "what you have" (`k_j`).
- divide by `sqrt(d_k)` to keep values numerically stable.

## Why attention score is required
Without it, every token would contribute equally.  
Attention score lets the model choose which tokens matter more for each token's output.

This solves:
- long-range dependencies (subject far from verb)
- context selection (which previous words matter now)
- dynamic focus per token and per layer

## Single-head self-attention

Given input matrix `X in R^{n x d_model}`:
- `Q = X W_Q`
- `K = X W_K`
- `V = X W_V`

Attention scores:
`S = Q K^T / sqrt(d_k)`

Attention weights:
`A = softmax(S)` row-wise

Output:
`O = A V`

Interpretation:
- each token attends to all tokens
- weights represent relevance

## Why multi-head?
One head may focus on syntax; another on entities; another on long-range dependencies.

For head `h`:
`O_h = Attention(Q_h, K_h, V_h)`

Concatenate:
`O = Concat(O_1, ..., O_H) W_O`

Benefit:
- richer subspace projections
- multiple relation types learned in parallel

## Pseudocode

```text
for each head h:
  Qh = X @ WQ[h]
  Kh = X @ WK[h]
  Vh = X @ WV[h]
  Ah = softmax((Qh @ Kh.T)/sqrt(dk))
  Oh = Ah @ Vh
O = concat(Oh for h in heads) @ WO
```
