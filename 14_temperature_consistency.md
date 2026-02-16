# Temperature in LLMs and Consistency

## What temperature does
Temperature rescales logits before softmax:
`p_i = exp(z_i / T) / sum_j exp(z_j / T)`

- `T < 1`: sharper distribution, more deterministic
- `T = 1`: original distribution
- `T > 1`: flatter distribution, more randomness

## Is "temperature ensures consistency" correct?
Partially.
- Lower temperature increases consistency.
- It does not guarantee consistency.
- Retrieval variation, prompt variation, and nondeterministic backends can still change outputs.

## Extreme cases
- `T -> 0`: nearly greedy decoding (argmax)
- very high `T`: random-like sampling

## Practical interview answer
Use low `T` for factual QA and extraction tasks.
Use moderate/high `T` for brainstorming and creative generation.

## Pseudocode

```text
logits = model(context)
scaled = logits / T
probs = softmax(scaled)
token = sample(probs)  # or argmax
```

