# MCP (Model Context Protocol): Uses

## What MCP is
MCP is a protocol that lets an LLM client connect to external tools/data providers in a structured way.

## Why useful
1. Standardized tool interface
2. Dynamic context loading (files, DB schema, APIs)
3. Better permission boundaries than ad-hoc shell access
4. Reusable integrations across IDE, agents, and apps

## Typical MCP resources
- File trees and file contents
- SQL schemas
- Docs/search indices
- App-specific business objects

## Flow

```text
LLM Client -> MCP Server: list resources/tools
LLM Client -> MCP Server: read resource / call tool
MCP Server -> LLM Client: structured response
LLM uses response for reasoning/action
```

## Interview angle
MCP is about interoperability and context orchestration, not model training math.

