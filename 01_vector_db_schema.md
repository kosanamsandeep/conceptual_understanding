# Schema of Vector Database

## Core idea
A vector DB stores:
1. Dense vectors `v_i in R^d`
2. Payload/metadata for each vector
3. An index structure for nearest-neighbor search

## Practical schema (generic)

```text
Record {
  id: string
  vector: float[d]
  metadata: {
    source_id: string,
    page: int,
    chunk_type: string,
    ...
  }
  text: string
}
```

## Distance math

Given query vector `q` and stored vector `v_i`:
- L2 distance: `d_i = ||q - v_i||_2 = sqrt(sum_j (q_j - v_ij)^2)`
- Cosine similarity: `s_i = (q . v_i) / (||q|| ||v_i||)`

Search returns top-k by smallest distance or largest similarity.

## Pseudocode flow

```text
for each chunk c:
  v = Embed(c.text)
  index.add(v)
  store_metadata(c.id, c.metadata, c.text)

q = Embed(user_query)
candidates = index.search(q, top_k)
results = attach_metadata(candidates)
return results
```

