# Reasoning Prompting: CoT, ToT, GoT and Related Methods

## Zero-shot, one-shot, few-shot

1. Zero-shot
- No examples, only instruction.

2. One-shot
- One input-output example.

3. Few-shot
- Multiple examples.

Why they help:
- They shape the conditional distribution `P(y | x, prompt)`.
- Examples move probability mass toward desired format and reasoning style.

## Math view of prompting
LLM predicts next token:
`P(token_t | token_<t, prompt, context)`

Prompt engineering changes the prefix, so hidden states and logits change:
- logits `z_t = W h_t + b`
- probabilities `p_t = softmax(z_t)`

## Why "thought" methods are essential
They improve performance on tasks where one-step next-token generation is not enough:
- multi-step math
- planning/search problems
- tool-use decisions
- constraint-heavy reasoning

Value added:
- decomposes hard tasks
- enables intermediate verification
- reduces single-path failure
- improves reliability with explicit control flow

## Core families

### 1) Chain of Thought (CoT)
Generate one explicit reasoning chain before final answer.

Value:
- better multi-step reasoning than direct answer.
- simple to apply.

Limitation:
- single reasoning path can still be wrong.

### 2) Self-Consistency over CoT
Sample multiple CoTs, aggregate by majority vote/best score.

Value:
- reduces variance from one bad chain.

### 3) Least-to-Most Prompting
Break complex problem into subproblems and solve in order.

Value:
- useful when dependencies are hierarchical.

### 4) Program of Thoughts (PoT)
Model writes executable steps (often code) for reasoning-heavy tasks.

Value:
- strong for math/symbolic problems due to deterministic execution.

### 5) ReAct (Reason + Act)
Interleave reasoning with actions/tools (search, calculator, DB query).

Value:
- grounded reasoning with external evidence.

### 6) Tree of Thoughts (ToT)
Generate multiple reasoning branches, evaluate, keep best branches.

Pseudocode:

```text
frontier = [initial_state]
for depth in 1..D:
  children = expand(frontier)
  scored = evaluate(children)
  frontier = top_b(scored)
return best(frontier)
```

### 7) Graph of Thoughts (GoT)
Generalizes ToT by allowing graph operations:
- merge nodes
- revisit nodes
- transform intermediate thoughts

Useful when reasoning has dependencies, not simple linear chains.

### 8) Debate / Critique prompting
Two or more candidate solutions critique each other; select/refine.

Value:
- catches reasoning errors through adversarial checking.

## Compact comparison

| Method | Search space | Main benefit | Typical use |
|---|---|---|---|
| CoT | 1 path | Better step-by-step reasoning | basic math, logic QA |
| Self-Consistency | many sampled paths | robustness to bad single chain | reasoning QA |
| Least-to-Most | ordered subtasks | dependency handling | compositional tasks |
| PoT | executable trace | deterministic arithmetic/symbolic ops | math, data transforms |
| ReAct | thought + tools | external grounding | retrieval/tool agents |
| ToT | tree | branch exploration | planning, puzzles |
| GoT | graph | merge/reuse thoughts | complex constrained reasoning |
| Debate/Critique | multiple agents/answers | error correction | high-stakes QA |

## Math lens for value
Standard decoding approximates:
`argmax_y P(y | x)`

Thought methods approximate search over latent reasoning paths `z`:
`y* = argmax_y sum_z P(y, z | x)`

In practice they use heuristics (sampling, scoring, pruning) to better explore high-quality `z`.

## Generic pseudocode template

```text
states = init_reasoning_states(input)
for step in 1..T:
  candidates = expand(states)
  scored = evaluate(candidates)      # model score, verifier, tool feedback
  states = select(scored, budget=B)  # prune/merge/vote
return finalize(states)
```
