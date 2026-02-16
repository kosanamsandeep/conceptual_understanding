# Vector DB Schema and Flow

This project uses a FAISS in-memory index (`IndexFlatL2`) plus a parallel metadata store (`chunks.pkl`).

## 1) Storage Model

### A. Vector Store (`data/index/faiss.index`)
- Engine: `faiss.IndexFlatL2`
- Distance: L2 (lower is better)
- Vector dtype: `float32`
- Shape: `[N, D]`
  - `N`: number of chunk embeddings
  - `D`: embedding dimension from the embedding model

### B. Metadata Store (`data/index/chunks.pkl`)
- Format: Pickle
- Object: `list[DocumentChunk]`
- Position alignment rule:
  - Vector at row `i` in FAISS corresponds to `chunks[i]` in `_chunks` list.

### C. Manifest (`data/index/manifest.json`)
- Tracks ingested PDFs for incremental updates.
- Per-file fields:
  - `mtime`
  - `size`

## 2) Logical Schema (`DocumentChunk`)

Each indexed item is a `DocumentChunk`:

```python
DocumentChunk(
  chunk_id: str,                     # e.g. "file.pdf:p2:3" or table id
  text: str,                         # text content (can be empty for table chunk)
  metadata: ChunkMetadata(
    source_id: str,                  # filename
    page: int,                       # page number
    section: str | None,             # optional section
    image_refs: Sequence[ImageRef],  # extracted image refs
    extra: Mapping[str, str],        # includes source_id, page, chunk_type
  ),
  tables: Sequence[TableRef],        # structured tables for table chunks
)
```

`TableRef` schema:

```python
TableRef(
  table_id: str,
  headers: Sequence[str],
  rows: Sequence[Mapping[str, Any]]
)
```

## 3) Ingestion Flow

1. Load PDFs -> produce `Document`.
2. Chunk content -> produce `Sequence[DocumentChunk]`.
3. Build embedding text per chunk (`chunk_to_embedding_text`):
   - text chunk: text + metadata
   - table chunk: rendered table text + metadata
4. Embed -> `Sequence[Sequence[float]]`.
5. `upsert(chunks, embeddings)`:
   - `faiss_index.add(vectors)`
   - `_chunks.extend(chunks)`
6. Persist:
   - `faiss.write_index(..., faiss.index)`
   - `pickle.dump(_chunks, chunks.pkl)`
   - write `manifest.json`

## 4) Query Flow

1. Embed query text -> query vector.
2. Search FAISS `top_k` -> `(distances, indices)`.
3. For each returned `idx`:
   - fetch `chunk = _chunks[idx]`
   - apply optional metadata filters via `chunk.metadata.extra`
4. Return `QueryResult`:
   - `chunk_id`, `text`, `metadata`, `score` (L2 distance), `tables`
5. Optional reranking in app layer:
   - combine inverse distance with token-overlap score.

## 5) Filterable Fields

Metadata filtering is currently implemented against `chunk.metadata.extra`.
Typical keys:
- `source_id`
- `page` (string form in `extra`)
- `chunk_type` (`text` or `table`)

## 6) Save Flow Diagram

```text
PDF files
   |
   v
PdfDocumentLoader -> Document[]
   |
   v
MetadataAwareChunker -> DocumentChunk[]  --------------------+
   |                                                         |
   v                                                         |
chunk_to_embedding_text -> text_for_embedding[]              |
   |                                                         |
   v                                                         |
OpenAITextEmbedder -> vectors[N,D]                           |
   |                                                         |
   v                                                         |
FaissInMemoryIndex.upsert()                                  |
   |                                                         |
   +--> FAISS IndexFlatL2 add(vectors) -> data/index/faiss.index
   |
   +--> _chunks.extend(DocumentChunk[]) -> data/index/chunks.pkl
   |
   +--> write manifest (mtime,size) -> data/index/manifest.json
```

## 7) Visual: How One Vector Is Stored

```text
Chunk i (DocumentChunk)
-----------------------
chunk_id: Statement_...:p6:table1
metadata.extra.chunk_type: "table"
tables[0].rows: [...structured rows...]

Embedding vector_i (float32, length D)
--------------------------------------
[0.012, -0.084, 0.221, ..., 0.005]

Alignment mapping
-----------------
FAISS row i  <-->  chunks.pkl[i]
```

## 8) Practical Notes

- This is not a relational schema; FAISS + pickle is a two-part aligned index.
- Deletions are not native in `IndexFlatL2`; changed/removed files trigger full rebuild in ingest logic.
- Retrieval quality depends on chunk alignment and table extraction quality.
