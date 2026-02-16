# Chunking Strategies (20) with Advantages and Use Cases

## Why chunking exists
LLMs and embedding models have context limits. Chunking converts long documents into retrievable units that preserve meaning.

## Interview quick answer
If asked to name one chunker: say `RecursiveCharacterTextSplitter` (or recursive semantic boundary chunking).  
If asked to name many: use this list.

## 20 chunking strategies

1. Fixed token chunking
- How: split every `N` tokens with optional overlap `O`.
- Advantage: fastest and deterministic.
- Use when: large homogeneous text and baseline retrieval.

2. Fixed character chunking
- How: split every `N` characters.
- Advantage: tokenizer-free and simple.
- Use when: lightweight pipelines or quick prototypes.

3. Sentence-based chunking
- How: group complete sentences up to a token limit.
- Advantage: better semantic coherence.
- Use when: QA on prose and articles.

4. Paragraph-based chunking
- How: split by paragraph boundaries.
- Advantage: preserves local context naturally.
- Use when: reports, manuals, policies.

5. Recursive boundary chunking
- How: split by `heading -> paragraph -> sentence -> token`.
- Advantage: high quality fallback behavior.
- Use when: mixed-format docs and uncertain structure.

6. Sliding window chunking
- How: window size `N`, stride `S = N - O`.
- Advantage: continuity across boundaries.
- Use when: narrative text where context bleed matters.

7. Section/header-aware chunking
- How: split by document headings and subheadings.
- Advantage: strong topical isolation.
- Use when: docs with reliable heading hierarchy.

8. HTML/DOM-aware chunking
- How: split by DOM nodes (`h1`, `p`, `li`, `table`).
- Advantage: preserves web page semantics.
- Use when: crawling websites/docs portals.

9. Markdown-aware chunking
- How: split by markdown headers/code fences/lists.
- Advantage: respects authored structure.
- Use when: engineering docs, READMEs, wikis.

10. Code-aware AST chunking
- How: chunk by function/class/module AST units.
- Advantage: preserves compilable logical units.
- Use when: code search and code RAG.

11. Table-aware chunking
- How: keep each table (or row blocks) as structured chunks.
- Advantage: high precision for numeric lookup.
- Use when: statements, invoices, BI reports.

12. Layout-aware PDF chunking
- How: use page layout blocks (columns/regions).
- Advantage: reduces misordered PDF text.
- Use when: scanned/complex financial PDFs.

13. Speaker-turn chunking
- How: split by conversation turns.
- Advantage: preserves dialogue state.
- Use when: call transcripts and chat logs.

14. Time-window chunking
- How: split transcript/audio text by time intervals.
- Advantage: aligns with media playback and events.
- Use when: meeting summarization and video QA.

15. Semantic similarity chunking
- How: merge adjacent sentences until semantic drift exceeds threshold.
- Advantage: dynamic chunk sizes around meaning.
- Use when: high-quality retrieval over varied writing styles.

16. Topic-model chunking
- How: segment by topic change (e.g., embeddings/clustering).
- Advantage: cleaner topic boundaries.
- Use when: long multi-topic documents.

17. Entity-centric chunking
- How: group content around named entities.
- Advantage: better entity-specific retrieval.
- Use when: legal, biomedical, compliance corpora.

18. Query-adaptive chunking
- How: create chunks at query time near matched spans.
- Advantage: high precision and smaller context.
- Use when: low-latency systems with expensive generation.

19. Hierarchical parent-child chunking
- How: store fine chunks + parent summary chunks.
- Advantage: supports zoom-in/zoom-out retrieval.
- Use when: multi-hop QA and long document reasoning.

20. Hybrid chunking
- How: combine structure-aware + semantic + overlap policies.
- Advantage: best practical quality in production.
- Use when: heterogeneous enterprise corpora.

## Simple overlap math
If document length is `L`, chunk size `N`, overlap `O`, stride `S = N - O`:
- approximate number of chunks:
`m ~= ceil((L - N)/S) + 1`

## Selection heuristics
1. Start with recursive chunking + small overlap.
2. Add structure-aware rules for tables/code/headers.
3. Tune chunk size using retrieval metrics (`p@k`, `r@k`).
4. Use hybrid chunking for production corpora.

## Pseudocode flow

```text
def chunk_document(doc):
  blocks = parse_structure(doc)         # headings, tables, paragraphs
  chunks = []
  for b in blocks:
    if is_table(b):
      chunks += table_chunk(b)
    elif is_code(b):
      chunks += ast_or_code_chunk(b)
    else:
      chunks += recursive_chunk(b, size=N, overlap=O)
  return chunks
```
