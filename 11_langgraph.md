# LangGraph: How It Works

## What it is
LangGraph is a graph-based orchestration framework for agent workflows.

## Why graph instead of chain
- supports loops and retries
- explicit state transitions
- deterministic + agentic steps together

## Graph model
- Nodes: functions/tools/LLM calls
- Edges: transition rules
- State: shared structured object updated across nodes

## Execution flow

```text
state0 -> NodeA -> NodeB
            |        |
            +--> NodeC (conditional)
NodeC -> NodeB (loop) until stop condition
```

## Pseudocode

```text
state = init_state(input)
node = START
while node != END:
  state = run(node, state)
  node = transition(node, state)
return state.output
```

