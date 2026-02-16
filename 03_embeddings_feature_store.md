# Embeddings, Vector Values, and Feature Store

## Are embedding values always between 0 and 1?
No. Embedding components can be negative or positive. Range depends on model.
- Some models output roughly centered values near 0.
- After normalization, vector norm is 1, but each component is still not restricted to `[0,1]`.

## What happens when you call an embedding model?
Input text -> tokenize -> transformer layers -> pooled hidden state -> projection -> embedding vector.

Mathematically:
- Tokens `t_1..t_n` -> embeddings `E in R^{n x d}`
- Transformer produces contextual states `H in R^{n x d}`
- Pooling/projection gives `z in R^d`
- Optional normalization: `z_hat = z / ||z||`

## Feature store (ML context)
A feature store is a managed system for storing/reusing model features.
- Offline store: training features
- Online store: low-latency serving features
- Ensures train/serve consistency

In RAG, vector DB is not the same as a classic feature store, but both store model-ready representations.

## Where non-normalized embeddings are commonly used

1. Dot-product retrieval systems trained with inner-product objective
- Example: recommendation/search stacks that optimize Maximum Inner Product Search (MIPS).
- Why non-normalized: vector magnitude can encode confidence/popularity/frequency signal.

2. Cross-modal models before final scoring calibration
- Example: some vision-language pipelines keep raw embeddings, then apply model-specific scaling later.
- Why non-normalized: downstream scorer expects raw scale.

3. Classification/regression heads on top of embeddings
- Example: embedding -> MLP for fraud/risk/churn.
- Why non-normalized: absolute magnitude may carry useful supervised signal.

4. Anomaly detection with Euclidean distance in latent space
- Example: autoencoder/representation monitoring.
- Why non-normalized: radial distance from origin can be part of anomaly behavior.

## Why normalization is required in many RAG/search systems

1. Removes length bias
- Without normalization, large-norm vectors dominate dot product even if direction is less similar.

2. Makes cosine similarity equivalent to dot product
- If `u_hat = u / ||u||`, `v_hat = v / ||v||`:
`u_hat . v_hat = cos(theta)`
- This gives a pure angular similarity signal.

3. Improves index stability across documents
- Chunk length/style can change raw norm.
- Normalization makes scores more comparable.

4. Better top-k behavior in semantic retrieval
- Retrieval focuses on semantic direction, not magnitude artifacts.

## Quick decision rule
- Use normalized vectors for semantic text retrieval unless your model/objective explicitly relies on magnitude.
- Keep non-normalized vectors when trained for MIPS or when downstream models use norm as signal.

## Pseudocode flow

```text
def embed(text):
  tokens = tokenize(text)
  H = transformer(tokens)
  z = pool_and_project(H)
  if use_cosine_or_semantic_retrieval:
    return normalize(z)
  return z
```
