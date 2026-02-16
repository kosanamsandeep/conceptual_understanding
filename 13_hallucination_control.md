# Preventing Hallucinations in Context-Grounded QA

## Important truth
You cannot guarantee zero hallucination in probabilistic LLMs. You can strongly reduce it.

## High-impact controls

1. Retrieval quality
- Better chunking, better embeddings, reranking.

2. Strict grounding prompt
- "Answer only from provided context."
- "If not in context, say not found."

3. Constrained decoding / structured outputs
- JSON schema
- extraction mode instead of free-form generation

4. Verification layer
- post-check if each claim has support span in context
- reject/abstain if unsupported

5. Confidence and abstention policy
- low retrieval score -> abstain
- no citation coverage -> abstain

## Lightweight math framing
Let `A` be answer tokens, `C` context.
Goal is maximize grounded likelihood:
`P(A | C, q)` while minimizing unsupported token mass.

Practical proxy:
- evidence coverage score
- citation recall per claim

## Pseudocode

```text
chunks = retrieve(query)
if weak(chunks):
  return "Not enough evidence."
answer = llm_generate(query, chunks, grounded_prompt)
if not verify_claims(answer, chunks):
  return "Not enough evidence."
return answer
```

