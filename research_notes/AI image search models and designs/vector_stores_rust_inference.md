# Embedded vector storage and Rust ML inference for a Tauri 2 desktop app on Windows (state as of 7 December 2026)

Method note: crate versions, dates, licences and download counts were read from the crates.io API on 2026-12-07 (cited per crate as `https://crates.io/crates/<name>`). GitHub release pages show day and month without a year; where a year is given below it comes from crates.io timestamps. Anything marked "earlier date" was confirmed only from an older source.

## Embedded vector stores usable in-process from Rust

### Takeaway
No candidate removes the need for SQLite as system of record; the realistic choices are (1) stay with SQLite BLOBs + own flat index (optionally `sqlite-vec` for SQL-side KNN), (2) add `usearch` or `hannoy` as a derived ANN index, or (3) adopt `qdrant-edge` (in-process, beta) or `lancedb` (heavy dependency) as a second store. `sqlite-vec` stable (0.1.9) is still brute force only; ANN (rescore/DiskANN, IVF disabled) exists only in 0.1.10 alphas whose last release was May 2026.

### Cited Findings

Version / licence table (crates.io, 2026-12-07):

| Crate | Newest | Newest stable | Last publish | Licence |
|---|---|---|---|---|
| sqlite-vec | 0.1.10-alpha.4 | 0.1.9 | 2026-05-18 | MIT/Apache-2.0 |
| sqlite-vss | 0.1.2 | 0.1.2 | 2023-08-06 | MIT/Apache-2.0 |
| rusqlite | 0.43.0 | 0.43.0 | 2026-11-15 | MIT |
| libsql | 0.10.0 | 0.10.0 | 2026-10-13 | MIT |
| turso (Rust rewrite) | 0.9.0-pre.8 | 0.8.4 | 2026-12-02 | MIT |
| lancedb | 0.42.1 | 0.42.1 | 2026-11-30 | Apache-2.0 |
| usearch | 2.26.6 | 2.26.6 | 2026-10-31 | Apache-2.0 |
| hnsw_rs | 0.3.5 | 0.3.5 | 2026-10-09 | MIT/Apache-2.0 |
| instant-distance | 0.6.1 | 0.6.1 | 2023-06-26 | MIT OR Apache-2.0 |
| hora | 0.1.1 | 0.1.1 | 2021-08-07 | Apache-2.0 |
| arroy | 0.9.0 | 0.9.0 | 2026-10-22 | MIT |
| hannoy | 0.3.0 | 0.3.0 | 2026-10-22 | MIT |
| qdrant-edge | 0.9.0 | 0.9.0 | 2026-10-22 | Apache-2.0 |
| diskann (Microsoft) | 0.63.0 | 0.63.0 | 2026-12-01 | MIT |
| duckdb (duckdb-rs) | 1.20001.0 | 1.20001.0 | 2026-11-20 | MIT |
| chroma (official client) | 0.15.0 | 0.15.0 | 2026-06-30 | Apache-2.0 |
| tantivy | 0.27.0 | 0.27.0 | 2026-10-17 | MIT |
| redb | 5.0.1 | 5.0.1 | 2026-12-02 | MIT OR Apache-2.0 |
| fjall | 3.1.13 | 3.1.13 | 2026-10-25 | MIT OR Apache-2.0 |

Sources: [sqlite-vec](https://crates.io/crates/sqlite-vec), [sqlite-vss](https://crates.io/crates/sqlite-vss), [rusqlite](https://crates.io/crates/rusqlite), [libsql](https://crates.io/crates/libsql), [turso](https://crates.io/crates/turso), [lancedb](https://crates.io/crates/lancedb), [usearch](https://crates.io/crates/usearch), [hnsw_rs](https://crates.io/crates/hnsw_rs), [instant-distance](https://crates.io/crates/instant-distance), [hora](https://crates.io/crates/hora), [arroy](https://crates.io/crates/arroy), [hannoy](https://crates.io/crates/hannoy), [qdrant-edge](https://crates.io/crates/qdrant-edge), [diskann](https://crates.io/crates/diskann), [duckdb](https://crates.io/crates/duckdb), [chroma](https://crates.io/crates/chroma), [tantivy](https://crates.io/crates/tantivy), [redb](https://crates.io/crates/redb), [fjall](https://crates.io/crates/fjall)

sqlite-vec
- Latest stable release is v0.1.9 (31 March [2026]); it is a bug-fix release (DELETE on vec0 tables with long metadata text). v0.1.7 (17 March) added proper DELETE with space reclamation and `>`,`>=`,`<`,`<=` constraints on the distance column for KNN pagination. — [sqlite-vec releases](https://github.com/asg017/sqlite-vec/releases)
- ANN is NOT in any stable release. v0.1.10-alpha.1 (31 March) is described as the initial alpha of new ANN indexes: rescore, IVF ("experimental, not enabled"), and DiskANN. alpha.2 notes that a DiskANN data-leak fix "makes DELETEs expensive for now". Latest pre-release is v0.1.10-alpha.4 (18 May); docs for the ANN features are described as coming soon. — [sqlite-vec releases](https://github.com/asg017/sqlite-vec/releases)
- No release of any kind has been published to crates.io since 2026-05-18 (about 6.5 months before this note). — [crates.io sqlite-vec](https://crates.io/crates/sqlite-vec)
- vec0 tables have metadata columns (the 0.1.9 fix concerns metadata text columns), so filtered KNN inside the virtual table exists. — [sqlite-vec releases](https://github.com/asg017/sqlite-vec/releases)
- Bit vectors: 1 bit per element, 32x smaller than float32; author reports roughly 5–10% accuracy loss depending on model for about 10x faster queries, and an anecdotal ~95% retained for OpenAI text-embedding-3-large. Matryoshka truncation is supported by slicing dimensions. (Earlier date: v0.1.0 post, August 2024.) — [sqlite-vec v0.1.0 post](https://alexgarcia.xyz/blog/2024/sqlite-vec-stable-release/index.html)
- The project is pure C with no dependencies and describes itself as pre-v1 (breaking changes possible). — [asg017/sqlite-vec](https://github.com/asg017/sqlite-vec)

sqlite-vss
- Not in active development; README directs users to sqlite-vec. It depended on Faiss. Last crate publish 2023-08-06. — [asg017/sqlite-vss](https://github.com/asg017/sqlite-vss/), [crates.io](https://crates.io/crates/sqlite-vss)

libSQL / Turso native vectors
- Vector search is built into libSQL without an extension. Column types: FLOAT64, FLOAT32, FLOAT16, FLOATB16, FLOAT8, FLOAT1BIT (e.g. `F32_BLOB(4)`); max 65,536 dimensions; functions `vector_distance_cos`, `vector_distance_l2` (L2 unsupported for 1-bit). — [Turso AI & embeddings docs](https://docs.turso.tech/features/ai-and-embeddings)
- ANN index is DiskANN: `CREATE INDEX ... (libsql_vector_idx(col, 'metric=cosine', ...))`, queried with `vector_top_k(idx, q, k)` which returns rowids to join. Settings: `max_neighbors` (default 3√D), `compress_neighbors` (float1bit…float32), `alpha` 1.2, `search_l` 200, `insert_l` 70. Index updates automatically with the table. — [Turso docs](https://docs.turso.tech/features/ai-and-embeddings)
- Filtering: partial indexes with a `WHERE` clause are possible; otherwise filters are applied in the outer query after `vector_top_k` (post-filter). — [Turso docs](https://docs.turso.tech/features/ai-and-embeddings)

LanceDB
- Rust crate `lancedb` 0.42.1 (2026-11-30), Apache-2.0, still 0.x. Docs for embedded 0.42.1 list pages for vector indexing, GPU indexing, BM25-based full-text search indexes, hybrid search, reranking, metadata filtering with scalar indexes, and compaction/garbage collection of old versions. — [crates.io lancedb](https://crates.io/crates/lancedb), [LanceDB docs index](https://docs.lancedb.com/_llms/embedded/0-42-1/documentation.txt)
- Multivector (late-interaction, ColBERT/ColPali style) search is documented, including a Rust example page. — [LanceDB Rust examples](https://lancedb.com/documentation/examples/examples_rust.html)
- Old FAQ said FTS was Tantivy-based and Python-only; the lancedb 0.40 Rust docs expose an FTS tokenizer configuration API, i.e. native FTS is reachable from Rust now. — [old FAQ](https://lancedb.github.io/lancedb/faq), [docs.rs lancedb](https://docs.rs/lancedb)
- Build friction: downstream crates vendor `protoc` (`protoc_bin_vendored`) because the lance dependency tree expects a protobuf compiler. — [rmcp-memex build.rs](https://docs.rs/crate/rmcp-memex/0.3.0/source/src/build.rs)

usearch
- 2.26.6, Apache-2.0. Rust crate is a wrapper over the C++ core via `extern "C"`. Rust supports add, search, remove, save, load, view (memory-mapped), user-defined metrics and filter predicates; batch operations and joins are not supported in Rust. — [usearch README on docs.rs](https://docs.rs/crate/usearch/latest/source/README.md)
- Filtering is a predicate evaluated during graph traversal: `index.filtered_search(&query, 10, is_odd)`. — [usearch README](https://docs.rs/crate/usearch/latest/source/README.md)
- Storage quantisation: f32, f16, bf16, e5m2, e4m3, i8, single-bit b1x8; i8 valid only for cosine-like metrics, b1x8 only for binary metrics (Hamming/Jaccard). — [usearch README](https://docs.rs/crate/usearch/latest/source/README.md); the GitHub main-branch README lists the default storage types as bf16, u1x8, i8, e4m3 with eleven in total — [unum-cloud/usearch](https://github.com/unum-cloud/usearch)
- The README states search does not promise an exact nearest neighbour (HNSW); exact mode is documented only for Python `search(..., exact=True)`. — [unum-cloud/usearch](https://github.com/unum-cloud/usearch)

arroy / hannoy (Meilisearch, LMDB-backed)
- Meilisearch replaced arroy (random-projection trees) with hannoy (HNSW on LMDB). hannoy: graph edges in compressed bitmaps, dynamic inserts and deletes without full re-index, filtering through RoaringBitmaps where the filter runs first and HNSW covers only matching documents, binary quantisation with Hamming distance. — [Meilisearch hannoy internals](https://www.meilisearch.com/docs/resources/internals/hannoy.md), [hannoy README](https://docs.rs/crate/hannoy/latest/source/README.md)
- Vendor benchmark, 1M documents, 768-dim: build 2,387 s (arroy) vs 506 s (hannoy); search latency 190 ms vs 29 ms; disk 16.19 GiB vs 4.03 GiB. 1536-dim binary-quantised: build 141 s vs 67 s; latency 168 ms vs 13 ms; disk 1.86 GiB vs 481 MiB. Hardware and recall are not given. — [Meilisearch hannoy internals](https://www.meilisearch.com/docs/resources/internals/hannoy.md)
- Sources conflict on when hannoy shipped in Meilisearch: docs say v1.29, an engineering write-up says experimental in v1.21. — [docs](https://www.meilisearch.com/docs/resources/internals/hannoy.md); [Kerollmops blog issue](https://github.com/Kerollmops/blog/issues/20)

Qdrant Edge
- `qdrant-edge` is a real in-process Rust crate (0.9.0, 2026-10-22, Apache-2.0). Qdrant describes it as running inside the application process with no background service, "SQLite for vector search"; status is Beta ("API and functionality may change"). API centres on an `EdgeShard` type (`create` at a path / `load`), with local vector + payload storage, snapshots, and optional sync to a Qdrant server; a guide covers on-device BM25 with a full-text index. — [Qdrant Edge docs](https://qdrant.tech/documentation/edge/), [crates.io qdrant-edge](https://crates.io/crates/qdrant-edge), [docs.rs qdrant-edge](https://docs.rs/qdrant-edge/)
- Total downloads are low (29,184 all-time, 22,102 recent), i.e. young and lightly adopted. — [crates.io qdrant-edge](https://crates.io/crates/qdrant-edge)

Milvus Lite
- Python package only (PyPI `milvus-lite`); sources conflict on Windows: older listings and a 2025-10-21 doc say Windows unsupported, the 3.2.2 listing says it works on Windows with CI on Python 3.10 only. No Rust in-process API was found. — [PyPI milvus-lite](https://pypi.org/project/milvus-lite/)

Chroma
- The official Rust crate `chroma` (0.15.0) and the community `chromadb` crate are HTTP clients; the official docs say the Rust client connects to a running Chroma server (`chroma run --path ...`). In-process PersistentClient is exposed through the Python package (backed by Rust internals), not as a Rust library API. — [docs.rs chroma](https://docs.rs/crate/chroma/latest), [Chroma clients docs](https://docs.trychroma.com/docs/run-chroma/clients.md)

DuckDB VSS
- The `vss` extension's HNSW index is still experimental: by default only on in-memory databases; persistence needs `SET hnsw_enable_experimental_persistence`, because WAL recovery is not implemented for custom indexes (crash can cause data loss/index corruption); every checkpoint re-serialises the whole index; deletes are only marked and need `PRAGMA hnsw_compact_index`. Docs advise against production use. — [DuckDB vss docs](https://duckdb.org/docs/current/core_extensions/vss)

Pure-Rust HNSW libraries
- `hnsw_rs` 0.3.5 is maintained (published 2026-10-09). `instant-distance` last published 2023-06-26 and `hora` 2021-08-07 (both effectively unmaintained). — [hnsw_rs](https://crates.io/crates/hnsw_rs), [instant-distance](https://crates.io/crates/instant-distance), [hora](https://crates.io/crates/hora)

### Inferences
- Fit ranking for a single-user desktop app with SQLite as system of record (inference from the findings above):
  1. SQLite BLOBs + in-memory flat index (current plan): zero new dependencies, exact, trivially filterable by pre-selecting rowids in SQL. Adequate to several hundred thousand vectors (see next section).
  2. `usearch` as a derived, rebuildable ANN index keyed by SQLite rowid: mature, Apache-2.0, f16/i8/b1 storage, mmap `view`, predicate filtering; costs a C++ toolchain at build time (MSVC on Windows; exact prerequisites not confirmed).
  3. `hannoy`: pure-Rust on LMDB (heed), transactional, pre-filter by RoaringBitmap matches the "SQL selects candidate ids, ANN searches within them" pattern; young (0.3.0) but in production inside Meilisearch.
  4. `qdrant-edge`: most feature-complete in-process engine (payload filtering, BM25), but beta, low adoption, and duplicates metadata outside SQLite.
  5. `lancedb`: capable (IVF/HNSW variants, FTS, multivector) but brings Arrow/DataFusion-scale dependencies; binary size and compile time were not measured (gap) and are widely expected to be large.
  6. Not a fit: sqlite-vss (dead), Milvus Lite and Chroma (Python/server only), DuckDB VSS (experimental persistence), hora/instant-distance (unmaintained).
- `sqlite-vec` is safe to use only as a brute-force KNN SQL function; planning on its ANN is risky because the alpha line has been silent since May 2026.
- libSQL offers DiskANN inside a SQLite-compatible file, but switching from rusqlite to the `libsql` crate changes the DB engine/fork and its filtering is post-filter (or partial index), which is weak for faceted image search.
- The Turso Rust rewrite (`turso` 0.8.4 stable, 0.9 pre-releases) is a separate, younger engine; do not assume libSQL vector features carry over.

### Gaps
- LanceDB Rust: no measured binary size, compile time, or Windows build report was found; exact index type list (IVF_PQ, IVF_HNSW_SQ, IVF_RQ, etc.) for 0.42.1 was not read from a primary page.
- usearch: Windows build prerequisites and feature flags (simsimd/fp16/openmp) not confirmed from a primary source; Rust `exact` search API not confirmed.
- qdrant-edge: Windows support, quantisation/multivector/sparse support, and memory footprint not stated on the page read.
- sqlite-vec: no 2026 benchmark for the alpha rescore/DiskANN indexes; `partition key` and int8 column details not re-verified for 0.1.9.
- A page at `https://sqlite.org/vec1/doc/trunk/doc/vec1test.md` appeared in search results, suggesting an SQLite-project "vec1" vector extension; the fetch failed, so its nature and status are unknown and worth a manual check.
- Memory-footprint figures per engine at 1M × 768 were not found.
- tantivy (0.27.0, MIT) was only version-checked; no comparison against FTS5 was researched.

## At what scale does exact brute-force search stop being adequate; SIMD crates; quantisation and Matryoshka

### Takeaway
Measured sqlite-vec numbers on an 8 GB M1 put exact float search at 41–89 ms for 500k × 960-dim and 17–35 ms for 1M × 128-dim in memory, so a flat index is comfortable to a few hundred thousand 768–1024-dim vectors and borderline at 1M. Binary quantisation + float rescoring keeps about 96% of retrieval quality at 32x less memory; int8 + rescoring about 99% at 4x.

### Cited Findings
- sqlite-vec author's benchmark (Mac M1 mini, 8 GB RAM; earlier date: Aug 2024), in-memory brute force, query time:
  - SIFT1M, 1M × 128-dim, k=20: faiss flat 10 ms; sqlite-vec static 17 ms; sqlite-vec vec0 33–35 ms; duckdb 46 ms; usearch exact 56 ms; numpy 136 ms.
  - GIST, 500k × 960-dim: sqlite-vec static 41 ms; usearch exact 46 ms; faiss 50 ms; sqlite-vec vec0 87–89 ms; duckdb 307 ms; numpy 581 ms.
  - On-disk vec0, 100k vectors: float 3072-dim 214 ms, 1536-dim 105 ms, 1024/768/384/192-dim all under 75 ms; bit vectors 3072-dim 11 ms.
  - On-disk vec0, 1M vectors: no float configuration under 100 ms (192-dim 192 ms; 3072-dim 8.52 s); bit vectors about 124 ms.
  — [sqlite-vec v0.1.0 post](https://alexgarcia.xyz/blog/2024/sqlite-vec-stable-release/index.html)
- Faiss wiki guidance: around 1M vectors the exhaustive index "becomes too slow"; single-thread is 5–12x slower than multithreaded in their runs (128-dim SIFT etc., hardware unspecified). — [Faiss wiki, Indexing 1M vectors](https://github.com/facebookresearch/faiss/wiki/Indexing-1M-vectors/d7df9b4bce370e54c15e96cd8a2fb2bf041025e7)
- Binary quantisation (mxbai-embed-large-v1, MTEB retrieval NDCG@10): 92.53% of float32 performance without rescoring; 96.45% with rescoring at rescore_multiplier 4 (no gain from higher multipliers); 32x memory reduction; retrieval speedup 15.05x min / 24.76x mean / 45.8x max. — [HF embedding quantization blog](https://huggingface.co/blog/embedding-quantization)
- int8 scalar quantisation (same model): about 97% without rescoring (52.79 vs 54.39), about 99% with rescore multiplier 4–5; 4x memory reduction; speedup 2.99x min / 3.66x mean / 4.8x max. — [HF embedding quantization blog](https://huggingface.co/blog/embedding-quantization)
- Vendor claim: binary quantisation + rescoring cut memory 96% while retaining "up to 95%" accuracy. — [MongoDB blog](https://mongodb.com/company/blog/product-release-announcements/binary-quantization-rescoring-96-less-memory-faster-search)
- Matryoshka truncation, measured (text models): MPNet Matryoshka at 64 of 768 dims kept 98.37% (STS-B) vs about 96.5% for a non-Matryoshka model; text-embedding-3-large at 256 dims scores MTEB 62.0 vs ada-002 at 1536 dims 61.0. — [sbert Matryoshka docs](https://sbert.net/examples/training/matryoshka/README.html), [Supabase blog](https://supabase.com/blog/matryoshka-embeddings)
- Mixed evidence: a code-retrieval paper reports 256-d retaining 99.9% of 768-d nDCG@10, while a paper table gives BGE-M3 NDCG@10 0.4316 at 256 dims vs 0.4780 at 1024 (about 90%). A 2026 paper reports that even random truncation has minimal impact until size is cut by at least 70%. — [arXiv 2608.19957](https://arxiv.org/pdf/2608.19957), [arXiv 2610.29722](https://arxiv.org/pdf/2610.29722), [arXiv 2605.16608](https://arxiv.org/html/2605.16608v1)
- SIMD crates: `simsimd` 6.5.16 (last published 2026-03-07) and `numkong` 7.8.7 (2026-11-01), both Apache-2.0 from the same author (ashvardanian). NumKong lists a Rust crate compatible with Windows, runtime dispatch to the best kernel per CPU, types f64/f32/bf16/f16/i8/u1x8, Hamming/Jaccard via popcount. Single-threaded 2048-dim dot product on Sapphire Rapids: f32 7.1, f16 11.5, i8 14.8 giga scalar-ops/s. — [crates.io simsimd](https://crates.io/crates/simsimd), [crates.io numkong](https://crates.io/crates/numkong), [NumKong README](https://github.com/ashvardanian/NumKong)
- `faer` 0.24.4 (MIT, repo now on Codeberg) and `ndarray` 0.17.2 are current. — [faer](https://crates.io/crates/faer), [ndarray](https://crates.io/crates/ndarray)

### Inferences
- Linear extrapolation from the in-memory M1 figure (41 ms for 500k × 960 f32 = 1.92 GB scanned) gives roughly 20 ms per GB scanned, single query. On that basis: 100k × 768 (0.31 GB) about 6–7 ms; 500k × 768 (1.5 GB) about 30 ms; 1M × 768 (3.1 GB) about 65 ms; 1M × 1024 (4.1 GB) about 85 ms. These are extrapolations, not measurements, and the workload is memory-bandwidth-bound, so a Windows laptop will differ.
- Practical threshold: exact f32 flat search stays under ~50 ms up to roughly 500k–750k vectors of 768 dims; at 1M it remains usable (<100 ms) only if vectors are kept in RAM (3–4 GB of the 32 GB) and scanned with SIMD, ideally multi-threaded (rayon over chunks). f16 or i8 storage halves or quarters bytes scanned.
- A two-stage flat design (1-bit Hamming scan over 1M × 1024 bits = 128 MB, then f32/i8 rescore of top 4×k) should cover 1M vectors in a few ms with ~96% of float quality by the HF numbers, postponing HNSW entirely. Recall for CLIP/SigLIP image embeddings specifically is unmeasured (see gaps).
- NumKong appears to be the successor line to SimSIMD (same author, newer and more frequently published), but the README read does not state this; treat as unconfirmed.

### Gaps
- No measured brute-force benchmark at 1M × 768/1024 on a Windows x86 laptop CPU (AVX2) was found; the only hard numbers are M1 (2024).
- No binary-quantisation or Matryoshka recall figures specifically for CLIP/SigLIP/SigLIP2 image embeddings were found; all measured figures are for text embedding models. SigLIP/CLIP models are generally not Matryoshka-trained, so truncation results for them are unknown.
- `std::simd` (portable SIMD) stabilisation status was not checked; unknown.
- No head-to-head Rust benchmark of simsimd/numkong vs faer vs ndarray+BLAS for batched dot products was found.

## Hybrid search in SQLite: FTS5 BM25 + vector search with RRF

### Takeaway
The established pattern is two independent top-N queries (FTS5 `MATCH` ordered by `bm25()`/`rank`, and vector KNN), fused by Reciprocal Rank Fusion on ranks only via a FULL OUTER JOIN; the known pitfalls are query sanitisation, filter-induced result shrinkage, and treating scores as comparable.

### Cited Findings
- RRF uses only `row_number()` rank within each result set; vector distances and FTS relevance scores are not comparable and are not combined directly. The reference SQL uses a full outer join over the two CTEs with coalesced rowids so documents found by only one method still score. — [Simon Willison, Oct 2024 (earlier date)](https://simonwillison.net/2024/Oct/4/hybrid-full-text-search-and-vector-search-with-sqlite/)
- FTS5 input must be sanitised: a Rust implementation strips FTS5 boolean keywords and punctuation with an allowlist so user text cannot inject operators or cause syntax errors; it also exposes per-source weights and the RRF constant k as tunables. — [semantic-memory search.rs](https://docs.rs/semantic-memory/0.5.0/src/semantic_memory/search.rs.html)
- Post-filtering after fusion can return fewer than k results when filters are aggressive; workaround is to raise inner limits before fusing. — [DEV Community tutorial](https://dev.to/soytuber/building-a-hybrid-rag-in-200-lines-sqlite-fts5-sqlite-vec-rrf-38h1)
- An arXiv preprint ("SQLite is Enough… scrydb") evaluates lexical, semantic and fused retrieval on FTS5 + sqlite-vec against IR benchmarks. — [arXiv 2608.24060](https://arxiv.org/pdf/2608.24060)

### Inferences
- For image search, FTS5 covers captions, OCR text, file names and EXIF strings; apply structured filters (date, folder, camera) as SQL predicates before both legs (pre-filter the candidate rowid set) rather than after fusion, which a flat in-process index makes trivial.
- When one leg is empty (e.g. query has no lexical hits), RRF degenerates to the other leg's order, which is the desired behaviour; weights should down-weight BM25 for short natural-language queries against sparse captions. (Design inference, not sourced.)
- FTS5 `bm25()` returns lower-is-better (negative) values; ordering mistakes are a classic bug. (From general SQLite knowledge; not re-verified in this pass.)

### Gaps
- Findings of the scrydb paper (which fusion wins, by how much) were not read beyond the abstract.
- No source was found on FTS5 tokenizer choice (unicode61 vs trigram) for multilingual captions/filenames in this context.

## Rust inference crates and execution providers on Windows

### Takeaway
`ort` is still a release candidate (2.0.0-rc.15, 19 Oct 2026; no 2.0.0 final), now on ONNX Runtime 1.31-era binaries with CUDA 13 only; DirectML is officially "in sustained engineering" with new work moved to Windows ML. The most practical 4 GB NVIDIA stack is ONNX Runtime via `ort` (CUDA EP primary, DirectML or CPU fallback) for detector + image/text encoders, plus llama.cpp (`llama-cpp-2` with `mtmd`, or a `llama-server` sidecar) for a small quantised VLM.

### Cited Findings

Version table (crates.io, 2026-12-07):

| Crate | Newest | Newest stable | Last publish | Licence |
|---|---|---|---|---|
| ort / ort-sys | 2.0.0-rc.15 | none (no stable 2.x) | 2026-10-19 | MIT OR Apache-2.0 |
| usls | 0.2.0-alpha.3 | 0.1.11 | 2026-02-05 | MIT |
| fastembed | 7.8.0 | 7.8.0 | 2026-11-22 | Apache-2.0 |
| candle-core | 0.11.1 | 0.11.1 | 2026-10-31 | MIT OR Apache-2.0 |
| burn | 0.23.0-pre.3 | 0.22.1 | 2026-11-30 | MIT OR Apache-2.0 |
| burn-import | 0.22.0 | 0.22.0 | 2026-10-06 | MIT OR Apache-2.0 |
| tract-onnx | 0.23.11 | 0.23.11 | 2026-11-27 | MIT OR Apache-2.0 |
| llama-cpp-2 | 0.1.161 | 0.1.161 | 2026-11-03 | MIT OR Apache-2.0 |
| llama_cpp (edgenai) | 0.3.2 | 0.3.2 | 2024-04-29 | MIT OR Apache-2.0 |
| mistralrs | 0.8.1 | 0.8.1 | 2026-04-02 | MIT |
| kalosm | 0.4.0 | 0.4.0 | 2025-02-09 | MIT/Apache-2.0 |
| hf-hub | 1.0.0 | 1.0.0 | 2026-07-10 | Apache-2.0 |

Sources: [ort](https://crates.io/crates/ort), [usls](https://crates.io/crates/usls), [fastembed](https://crates.io/crates/fastembed), [candle-core](https://crates.io/crates/candle-core), [burn](https://crates.io/crates/burn), [burn-import](https://crates.io/crates/burn-import), [tract-onnx](https://crates.io/crates/tract-onnx), [llama-cpp-2](https://crates.io/crates/llama-cpp-2), [llama_cpp](https://crates.io/crates/llama_cpp), [mistralrs](https://crates.io/crates/mistralrs), [kalosm](https://crates.io/crates/kalosm), [hf-hub](https://crates.io/crates/hf-hub)

ort
- Release history in 2026: rc.11 (2026-01-07, ONNX Runtime 1.23.2; TensorRT RTX builds; Intel macOS dropped; MSRV 1.88), rc.12 (2026-03-05, multiversioned ORT 1.17–1.24 via `api-*` features; CUDA 12 and 13 builds), rc.13 (2026-07-28, ORT 1.28; execution providers compile-time gated by Cargo features; CUDA 12 binaries dropped, CUDA 13 only; DirectML API added), rc.14 (2026-10-12, ORT 1.31.0; `ort::init().build()` required; CUDA builds for RTX 50xx; OpenVINO prebuilt for Windows/Linux x64; MSRV 1.92), rc.15 (2026-10-19; fixes 30+ instances of undefined behaviour, memory leaks; breaking `run_async` change). — [pykeio/ort releases](https://github.com/pykeio/ort/releases), dates from [crates.io ort](https://crates.io/crates/ort)
- 2.0 is not final: rc.11 notes said the next big release "should be, finally, 2.0.0" but four more RCs followed, each with breaking changes. — [pykeio/ort releases](https://github.com/pykeio/ort/releases)
- CUDA EP prebuilt binaries target CUDA ≥ 13.2 and cuDNN ≥ 9.23, which must be installed and on `PATH`; supported x86_64 compute capabilities are 7.5, 8.x, 9.x, 12.x; other GPUs require building ONNX Runtime from source. — [ort execution providers doc (repo source)](https://raw.githubusercontent.com/pykeio/ort/main/docs/content/perf/execution-providers.mdx)
- EP fallback: EPs are tried in registration order, unsupported operators fall to the next EP then CPU; if no EP registers, ONNX Runtime silently uses CPU unless `.error_on_failure()` is set; `is_available()` reports whether the linked build includes an EP. `copy-dylibs` (default) symlinks/copies needed dylibs into `target` (copied on Windows without Developer Mode). TensorRT and CUDA EPs are separate dynamic libraries loaded at registration; DirectML needs helper dylibs. WebGPU EP binaries exist for Windows/macOS/Linux but it is labelled experimental ("may produce incorrect results/crashes"). — [ort execution providers doc](https://raw.githubusercontent.com/pykeio/ort/main/docs/content/perf/execution-providers.mdx)
- Linking: `load-dynamic` feature is the recommended dynamic strategy; library path set at runtime via `ort::init_from(path)` or `ORT_DYLIB_PATH` (relative to the executable), and the app can still start if the library is missing. With compile-time dynamic linking on Windows, DLLs must be on `PATH` or in the executable's folder. — [ort linking doc](https://raw.githubusercontent.com/pykeio/ort/main/docs/content/setup/linking.mdx)
- rc.10 (2025) added alternative backends `ort-tract` and `ort-candle` behind the same API. — [pykeio/ort releases](https://github.com/pykeio/ort/releases)

DirectML and Windows ML
- Microsoft Learn (page updated 2026-01-09): "DirectML is in sustained engineering. DirectML continues to be supported, but new feature development has moved to Windows ML for Windows-based ONNX Runtime deployments." — [Introduction to DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml)
- Windows ML EP page (updated 2026-11-20): included providers are CPU, DirectML (labelled "legacy"), and an experimental Windows ML CG EP. Downloaded on demand (Windows 11 24H2 build 26100+): AMD GPU, NvTensorRtRtx (NVIDIA), OpenVINO (Intel), QNN (Qualcomm), VitisAI (AMD), WebGPU (experimental); MIGraphX is deprecated in Windows ML 2.x. NvTensorRtRtx requires GeForce RTX 30xx or newer, minimum recommended driver 32.0.15.5585. — [Windows ML execution providers](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers)
- Windows ML reached general availability on 2025-09-23. — [Windows Developer Blog](https://blogs.windows.com/windowsdeveloper/2025/09/23/windows-ml-is-generally-available-empowering-developers-to-scale-local-ai-across-windows-devices)
- TensorRT RTX EP: targets RTX GPUs (Ampere and later); package just under 200 MB; engines are JIT-compiled on the end-user device "in seconds", with optional AOT EP-context models and a runtime cache; the built-in EP is deprecated in favour of NVIDIA's standalone plugin (TensorRT-RTX-EP-ABI repo). — [ONNX Runtime TensorRT RTX EP docs](https://onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html)

usls
- Stable 0.1.11 (10 Jan [2026]); newest 0.2.0-alpha.3 published 2026-02-05, which upgraded to ort 2.0.0-rc.11 and added the TensorRT-RTX EP. No crates.io release since (10 months). Low adoption: 35,287 total downloads. Licence MIT. — [usls releases](https://github.com/jamjamjon/usls/releases), [crates.io usls](https://crates.io/crates/usls)
- Model zoo (main branch README): YOLOv5–v13, YOLO26, RT-DETR v1/v2/v4, RF-DETR, D-FINE, DEIM/DEIMv2; open-set GroundingDINO, MM-GDINO, LLMDet, OWLv2, YOLO-World, YOLOE; embeddings CLIP, jina-clip-v1/v2, MobileCLIP, SigLIP, SigLIPv2, DINOv2, DINOv3; VLMs Florence-2 (FP32/FP16), Moondream2 (Q8/Q4f16 only), SmolVLM/SmolVLM2, FastVLM; SAM3 added in 0.1.11. EPs listed: CPU, CUDA, TensorRT, TensorRT-RTX, CoreML, OpenVINO, DirectML. Requires ONNX Runtime ≥ 1.22.0. — [jamjamjon/usls](https://github.com/jamjamjon/usls)

fastembed-rs
- 7.8.0 (2026-11-22), Apache-2.0; pins `ort = "=2.0.0-rc.15"`. — [crates.io fastembed](https://crates.io/crates/fastembed), [fastembed-rs README](https://github.com/Anush008/fastembed-rs)
- Image embedding models: Qdrant/clip-ViT-B-32-vision (default), Qdrant/resnet50-onnx, Unicom-ViT-B-16/B-32, nomic-embed-vision-v1.5. SigLIP is not listed. Text side includes clip-ViT-B-32-text, BGE, E5, nomic, mxbai, GTE, ModernBERT, EmbeddingGemma-300m, Qwen3-Embedding (candle backend). Rerankers: bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v1-turbo-en, jina-reranker-v2-base-multilingual. Sparse: SPLADE++, bge-m3. — [fastembed-rs README](https://github.com/Anush008/fastembed-rs)

candle
- candle-core 0.11.1 (2026-10-31). Example directories on main include: clip, chinese_clip, mobileclip, siglip, dinov2, dinov2reg4, blip, moondream, llava, paligemma, pixtral, colpali, paddleocr-vl, gemma4, segment-anything, depth_anything_v2, trocr, plus quantized-* (gemma, phi, qwen3, t5, etc.). Not present: florence2, dinov3, smolvlm, yolo (as a directory name). — [candle examples directory](https://github.com/huggingface/candle/tree/main/candle-examples/examples)
- README lists YOLO-v3/v8 among supported models and "quantization support using the llama.cpp quantized types" (GGUF/GGML). CUDA via `--features cuda` (`cudnn` optional). Windows CUDA caveat: a `LoadLibraryExW` error requires copying/renaming `nvcuda.dll`→`cuda.dll`, `cublas64_12.dll`→`cublas.dll`, `curand64_10.dll`→`curand.dll` (paths shown for CUDA 12.4). — [huggingface/candle README](https://github.com/huggingface/candle)

burn
- Stable 0.22.1; 0.23.0-pre.3 published 2026-11-30. ONNX import moved to the `burn-onnx` repo; its 0.21.0 release (14 May 2026) claims 160 of 201 catalogued ONNX operators, opsets 1–24; it generates Rust code at build time and runs on any Burn backend (CPU, wgpu, etc.); custom-op hooks cover gaps. Figures are the project's own. — [crates.io burn](https://crates.io/crates/burn), [Burn ONNX 0.21.0 release post](https://burn.dev/blog/release-burn-onnx-0.21.0/)

llama.cpp bindings
- `llama-cpp-2` 0.1.161 (2026-11-03) has feature flags `cuda`, `cuda-no-vmm`, `vulkan`, `metal`, `webgpu`, `opencl`, `rocm`, `mtmd`, `dynamic-link`, `dynamic-backends`, `openmp` (default), `llguidance`. The `mtmd` module wraps llama.cpp's multimodal library (text, image, audio inputs). — [llama-cpp-2 features](https://docs.rs/crate/llama-cpp-2/latest/features), [mtmd.rs source](https://docs.rs/crate/llama-cpp-2/latest/source/src/mtmd.rs)
- A downstream crate documents `cargo build --features "vulkan,mtmd"` and describes Vulkan as the cross-vendor option on Linux/Windows when CUDA is not set up; backends need the native toolchain/SDK on the build host. — [rig-llama-cpp docs](https://docs.rs/rig-llama-cpp/0.1.1/src/rig_llama_cpp/lib.rs.html)
- The older `llama_cpp` (edgenai) crate has not been published since 2024-04-29. — [crates.io llama_cpp](https://crates.io/crates/llama_cpp)

mistral.rs / kalosm / tract
- mistral.rs: GitHub README shows v0.9.5 and vision support for Gemma 4 and LFM-VL-class models, quantisation via GGUF (2–8 bit), UQFF and in-situ quantisation (ISQ), plus embedding models; Rust crate `mistralrs`. crates.io, however, shows `mistralrs` 0.8.1 last published 2026-04-02 — the crates.io release lags the repo. — [mistral.rs README](https://github.com/EricLBuehler/mistral.rs); [crates.io mistralrs](https://crates.io/crates/mistralrs)
- kalosm 0.4.0 last published 2025-02-09 (stale for 22 months). — [crates.io kalosm](https://crates.io/crates/kalosm)
- tract-onnx 0.23.11 (2026-11-27) is actively released. — [crates.io tract-onnx](https://crates.io/crates/tract-onnx)

### Inferences
- RTX 3050 Ti is Ampere (compute capability 8.6), so it is inside ort's prebuilt CUDA 13 support range ("8.x") and meets the "RTX 30xx and above" requirement for TensorRT RTX / NvTensorRtRtx. (Compute-capability value is from general knowledge, not a fetched source.)
- Version friction is the main risk in the current plan: `usls` newest release pins ort rc.11 (ORT 1.23) while `ort` is at rc.15 (ORT 1.31, CUDA 13 only, EPs feature-gated since rc.13) and `fastembed` pins rc.15 exactly. `ort-sys` links a native library, so two ort versions cannot coexist in one binary; using usls 0.2.0-alpha.3 forces the whole app onto rc.11 and its older CUDA 12/13 binaries, and rules out fastembed 7.8. Options: depend on usls from git main (if it tracks newer ort — unverified), or use `ort` directly and port only the pre/post-processing needed (YOLO/RT-DETR NMS, SigLIP preprocessing), which is a modest amount of code.
- Recommended practical combination for detector + image encoder + text encoder + small VLM on 4 GB VRAM (inference):
  - ONNX models through `ort` rc.15 with `load-dynamic`, EP order: CUDA (or TensorRT RTX once packaging is settled) → DirectML → CPU. DirectML remains the only zero-install GPU path for non-NVIDIA Windows machines even though it is in sustained engineering; Windows ML's vendor EPs need Windows 11 24H2+ and the Windows App SDK (no Rust-first story found).
  - VLM through llama.cpp: either in-process `llama-cpp-2` with `cuda`/`vulkan` + `mtmd`, or a `llama-server` sidecar. GGUF Q4 quantisation and partial GPU offload are what make a 2–4B-parameter VLM fit beside the encoders in 4 GB; ONNX VLMs via usls (Florence-2, Moondream2 Q4f16, SmolVLM) are the alternative that avoids a second runtime.
  - Do not hold all models on the GPU simultaneously: run indexing as phases (detector → encoder → captioner) or load/unload sessions, since 4 GB VRAM cannot hold detector + SigLIP-class encoder + VLM plus CUDA/cuDNN context overhead.
- candle is the best pure-Rust fallback (SigLIP, CLIP, DINOv2, Moondream, PaliGemma examples) and avoids ONNX Runtime DLLs, but requires a CUDA toolkit at build time and has Windows DLL-naming quirks; burn/tract are not competitive for GPU transformer inference on Windows today (burn-onnx operator coverage 160/201; tract is CPU-oriented — the latter from general knowledge, not verified here).
- `ort` never reaching 2.0 final is a process issue rather than a quality signal: 29.6M downloads and rc.15's UB/memory fixes suggest it is the de facto standard; pin an exact RC (`=2.0.0-rc.15`) and expect breaking changes per RC.

### Gaps
- ort.pyke.io returned HTTP 403; the EP/platform matrix widget (which EPs have prebuilt binaries per platform, e.g. DirectML, TensorRT, NV TensorRT RTX on Windows x64) could not be read. Whether `download-binaries` ships CUDA+DirectML in one Windows binary is unknown.
- Exact ONNX Runtime version targeted by rc.15 is not stated in its notes (rc.14 says 1.31.0).
- Whether usls git main has moved past ort rc.11 is unknown; release cadence appears to have stalled after Feb 2026 on crates.io.
- No measured VRAM/latency numbers for specific model combinations on a 4 GB card were gathered in this pass.
- Windows build prerequisites for `llama-cpp-2` `cuda`/`vulkan` (CUDA toolkit version, Vulkan SDK, CMake/clang) not confirmed from a primary source; no prebuilt-binary option was found for the crate.
- tract GPU support and mistral.rs Windows CUDA requirements not verified. mistral.rs model names on the README (e.g. "Muse Glimmer 30B", "Inkling 2 Mini") could not be cross-checked and should be treated cautiously.
- Whether Windows ML (WinRT/Windows App SDK APIs, `ExecutionProviderCatalog`) is usable from Rust via the `windows` crate (0.101.0) was not researched.
- CUDA 13 minimum NVIDIA driver version for end users is unknown from this pass.

## Shipping models and runtimes with a Tauri app; Tauri version status

### Takeaway
Tauri stable is 2.13.0 (2026-11-28); Tauri 3 exists only as alphas (3.0.0-alpha.3). Models and CUDA-class runtimes should be downloaded on first run rather than bundled: NSIS installers are limited to about 2 GB, and CUDA/cuDNN are not redistributed by `ort`.

### Cited Findings
- `tauri` 2.13.0 published 2026-11-28 is the newest and newest-stable version on crates.io (crates.io does not list 3.0 alphas as `newest`, so they are either tagged pre-release behind 2.13 by date or published under the same crate earlier). — [crates.io tauri](https://crates.io/crates/tauri), [tauri releases](https://github.com/tauri-apps/tauri/releases)
- Tauri 3 alpha tags exist: `tauri-v3.0.0-alpha.0` (removed `tauri::Wry`, `tauri::Cef` and related runtime items from the public surface; gtk4 work) and `tauri-v3.0.0-alpha.3` (adds `Plugin::cleanup_before_exit` so plugins can release resources such as sidecar processes; pulls in Tauri 2.12 changes; published to crates.io; listed as "2 months ago" at fetch time, i.e. roughly October 2026). No beta or stable 3.0 was found. — [newreleases.io tauri 3.0.0-alpha.3](https://newreleases.io/project/github/tauri-apps/tauri/release/tauri-v3.0.0-alpha.3), [newreleases.io tauri 3.0.0-alpha.0](https://newreleases.io/project/github/tauri-apps/tauri/release/tauri-v3.0.0-alpha.0)
- Sidecars: executables listed in `bundle.externalBin` (paths relative to `src-tauri`), each file named with a `-$TARGET_TRIPLE` suffix; spawned from Rust with `app.shell().sidecar(name)` (shell plugin) returning an event receiver and child handle (stdout/stdin); frontend use needs `shell:allow-execute`/`shell:allow-spawn` capability entries with `"sidecar": true` and argument validators. — [Tauri sidecar docs](https://v2.tauri.app/develop/sidecar/)
- Known sidecar bug report: NSIS installer did not replace an `externalBin` sidecar when reinstalling the same version (stale binary). — [tauri issue #15134](https://github.com/tauri-apps/tauri/issues/15134)
- Bundler `resources` option copies files/directories (globs supported) into the bundle. — [tauri-bundler README](https://docs.rs/crate/tauri-bundler/2.9.2/source/README.md)
- NSIS: official wiki says NSIS can compile installers up to about 2 GB (limit applies to total installer data; individual files also capped at 2 GB); the NSISBI fork lifts this. — [NSIS wiki](https://nsis.sourceforge.io/I_get_an_error_when_compiling_large_installers), [NSISBI](https://sourceforge.net/projects/nsisbi/)
- ONNX Runtime CUDA EP via ort requires CUDA ≥ 13.2 and cuDNN ≥ 9.23 to be installed and on `PATH` (not shipped by ort); `load-dynamic` + `ort::init_from(path)` lets the app choose the onnxruntime library at runtime and start without it. — [ort execution providers doc](https://raw.githubusercontent.com/pykeio/ort/main/docs/content/perf/execution-providers.mdx), [ort linking doc](https://raw.githubusercontent.com/pykeio/ort/main/docs/content/setup/linking.mdx)
- TensorRT RTX EP package is just under 200 MB and compiles engines on-device in seconds. — [ONNX Runtime TensorRT RTX EP docs](https://onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html)
- `hf-hub` reached 1.0.0 (2026-07-10), Apache-2.0. — [crates.io hf-hub](https://crates.io/crates/hf-hub)

### Inferences
- Recommended packaging (inference): ship a small installer containing the app, CPU `onnxruntime.dll` + DirectML helper DLLs as `resources`; on first run detect the GPU, then download (a) models via `hf-hub` into an app-data cache with checksum and resume, and (b) an optional "NVIDIA acceleration pack" (onnxruntime CUDA provider DLLs + CUDA 13/cuDNN 9 redistributable DLLs, on the order of 1–2 GB — size not measured) into app data, loaded through `ort::init_from`. NVIDIA redistribution terms for the CUDA/cuDNN DLLs must be checked.
- GPU detection/fallback: register EPs with `.error_on_failure()` in a probe session, catch the error and step down CUDA → DirectML → CPU; persist the working choice. Silent CPU fallback is the default and hides misconfiguration.
- Sidecar vs in-process: a `llama-server` sidecar isolates VRAM-heavy VLM crashes, allows using upstream prebuilt CUDA/Vulkan binaries (no C++/CUDA build in CI), and can be killed to free VRAM between phases; cost is process management and the reinstall staleness bug above. In-process `ort` is preferable for the detector/encoders (batching, zero-copy tensors). A Python sidecar would add hundreds of MB and is unnecessary given the ONNX/GGUF coverage.
- Staying on Tauri 2.x is the correct choice for a December 2026 start; Tauri 3 is alpha with breaking plugin/runtime changes.

### Gaps
- Tauri/WiX MSI size limits and Tauri-specific guidance on very large bundles were not found; Tauri updater behaviour with large resource sets not researched.
- Exact size of the CUDA 13 + cuDNN 9 runtime DLL set needed by the ONNX Runtime CUDA EP is unknown.
- Tauri 3 roadmap/timeline (beta/stable dates) not found; alpha.3 exact date not shown.
- No source checked on code-signing/SmartScreen implications of downloading DLLs post-install.

## Image decoding, thumbnailing and EXIF in Rust

### Takeaway
Crate versions are current and permissively licensed for the common path (`image`, `zune-*`, `fast_image_resize`, `kamadak-exif`, `jxl-oxide`); HEIC and RAW are the licence/packaging problem areas (libheif native dependency and HEVC patents; LGPL RAW crates). Most qualitative comparison questions here could not be sourced in this pass.

### Cited Findings

| Crate | Newest stable | Last publish | Licence |
|---|---|---|---|
| image | 0.25.10 | 2026-03-10 | MIT OR Apache-2.0 |
| zune-image | 0.5.0 | 2026-01-24 | MIT OR Apache-2.0 OR Zlib |
| zune-jpeg | 0.5.15 (0.5.16-rc3 newest) | 2026-10-19 | MIT OR Apache-2.0 OR Zlib |
| fast_image_resize | 6.2.0 | 2026-11-20 | MIT OR Apache-2.0 |
| libvips (bindings) | 2.3.0 | 2026-06-19 | MIT (bindings) |
| libheif-rs | 3.0.0 | 2026-08-18 | MIT (bindings) |
| rawloader | 0.37.2 | 2026-08-15 | LGPL-2.1 |
| rawler (dnglab) | 0.8.0 | 2026-08-30 | LGPL-2.1 |
| imagepipe | 0.5.1 | 2026-08-15 | LGPL-3.0-only |
| libraw-rs | 0.0.4 | 2021-02-02 | MIT/Apache-2.0 |
| rsraw (LibRaw wrapper) | 0.1.1 | 2026-03-21 | MIT |
| kamadak-exif | 0.6.2 | 2026-11-05 | BSD-2-Clause |
| nom-exif | 3.8.0 | 2026-09-07 | "non-standard" per crates.io |
| little_exif | 0.6.23 | 2026-01-13 | MIT OR Apache-2.0 |
| jxl-oxide | 0.12.6 | 2026-05-29 | MIT OR Apache-2.0 |
| ravif (AVIF encode) | 0.13.0 | 2026-01-19 | BSD-3-Clause |
| windows | 0.101.0 | 2026-11-30 | MIT OR Apache-2.0 |

Sources: [image](https://crates.io/crates/image), [zune-image](https://crates.io/crates/zune-image), [zune-jpeg](https://crates.io/crates/zune-jpeg), [fast_image_resize](https://crates.io/crates/fast_image_resize), [libvips](https://crates.io/crates/libvips), [libheif-rs](https://crates.io/crates/libheif-rs), [rawloader](https://crates.io/crates/rawloader), [rawler](https://crates.io/crates/rawler), [imagepipe](https://crates.io/crates/imagepipe), [libraw-rs](https://crates.io/crates/libraw-rs), [rsraw](https://crates.io/crates/rsraw), [kamadak-exif](https://crates.io/crates/kamadak-exif), [nom-exif](https://crates.io/crates/nom-exif), [little_exif](https://crates.io/crates/little_exif), [jxl-oxide](https://crates.io/crates/jxl-oxide), [ravif](https://crates.io/crates/ravif), [windows](https://crates.io/crates/windows)

- `zune-jpeg` has 191.7M total downloads against `zune-image` 164k: the JPEG decoder is very widely used (it is pulled in transitively), the `zune-image` umbrella crate is not. — [zune-jpeg](https://crates.io/crates/zune-jpeg), [zune-image](https://crates.io/crates/zune-image)
- `libheif-rs` is a safe wrapper over `libheif-sys` requiring a system libheif (minimum 1.17 per an older README) and can register decoder hooks for the `image` crate. The underlying libheif is listed with GPL-3.0 / LGPL-3.0 / MIT licence options. — [libheif-rs on docs.rs](https://docs.rs/crate/libheif-rs/latest), [libheif Go package listing](https://pkg.go.dev/github.com/strukturag/libheif@v1.20.1)
- Pure-Rust HEIC decoders now exist: `heic` (0.1.5, SIMD, no C/C++ deps) and `heifer` (0.3.21, decoder and encoder). The `heic` crate carries a notice that HEVC in HEIF may be covered by third-party patents (Access Advance pool) depending on jurisdiction and distribution model. — [heic crate](https://docs.rs/crate/heic/0.1.5), [heifer crate](https://docs.rs/crate/heifer/0.3.21)
- `heif-rs` (26.6.0) downloads a prebuilt static libheif at build time so the host needs no libheif install; its docs.rs build failed for that version. — [heif-rs](https://docs.rs/crate/heif-rs/26.6.0)

### Inferences
- Baseline pipeline (inference): `image` (with zune-jpeg under the hood) or `zune-jpeg` directly for decode, `fast_image_resize` for SIMD resizing to model input and thumbnails, `kamadak-exif` (BSD-2, most downloaded, read-only) for EXIF, `jxl-oxide` for JPEG XL decode. For JPEG, DCT-domain downscaled decode (decode at 1/2, 1/4, 1/8) matters more for indexing throughput than resize speed; whether zune-jpeg exposes this was not verified.
- RAW: the maintained pure-Rust decoders (`rawloader`, `rawler`) are LGPL-2.1, which under static linking (Rust default) imposes relinking obligations on a closed-source app; extracting the embedded JPEG preview from RAW files (which most RAWs contain) avoids full demosaic and may avoid the dependency entirely for search purposes. LibRaw wrappers are either stale (`libraw-rs`, 2021) or very young (`rsraw`).
- HEIC on Windows: options are (a) pure-Rust `heic`/`heifer` (young, 0.x), (b) libheif + libde265 (LGPL, C++ build, as the Lap app does), or (c) OS codecs through WIC, which pushes HEVC licensing to the OS/Store extension but is Windows-only and depends on the user having the HEIF/HEVC extensions installed (this last point is from general knowledge, not sourced here).
- libvips offers the fastest full pipeline but means shipping a large set of native DLLs on Windows; not justified unless measurements show the pure-Rust path is a bottleneck.

### Gaps
- No source was obtained for: `image` vs `zune-image` performance comparison; `image` crate's current built-in format list (AVIF decode, JPEG XL, HEIC hooks) for 0.25.10; `fast_image_resize` benchmark numbers; AVIF decode options (dav1d vs rav1d).
- Windows thumbnail cache (`IShellItemImageFactory`, `IThumbnailCache`) and WIC usage from Rust via the `windows` crate: searched, nothing returned; unverified.
- nom-exif licence text ("non-standard" on crates.io) not inspected; little_exif vs kamadak-exif vs nom-exif feature comparison (write support, HEIC/video metadata) not sourced.

## Existing Rust/Tauri apps doing local ML image search

### Takeaway
The closest open-source precedent, Lap, uses Tauri 2 + Rust + SQLite + ONNX Runtime with CLIP and InsightFace, and native C libraries (LibRaw, libheif, libjpeg-turbo, FFmpeg) for decoding; other Tauri apps in this space fall back to Python sidecars.

### Cited Findings
- Lap (julyx10/lap): desktop photo manager for macOS, Windows (x64/ARM64) and Linux; Tauri (tauri-cli ^2.0.0) + Rust core, Vue/Vite/Tailwind frontend; SQLite database; ONNX Runtime as local inference engine; CLIP for image-text search (variant unspecified); InsightFace for face detection/recognition; LibRaw for RAW decode and thumbnails; libheif + libde265 for HEIC; libjpeg-turbo for JPEG; FFmpeg for video; exiftool-rs for metadata; licence GPL-3.0-or-later. Vector index method is not stated in the README. — [Lap README](https://raw.githubusercontent.com/julyx10/lap/main/README.md)
- Mirafold: Tauri 2 app using a Python sidecar for CLIP search and face recognition (no Rust-native inference). — [Mirafold mirror page](https://gh.r-mj.com/amys94fr/Mirafold)
- PictoPy (AOSSIE): Tauri with Rust + Python backend, ONNX Runtime for object detection and face recognition. — [PictoPy wiki](https://github.com/AOSSIE-Org/PictoPy/wiki)
- `open_clip_inference` crate (0.4.0): runs OpenCLIP-family models in Rust on `ort`, has a `cuda` feature and a semantic image search example; notes that on Windows `ORT_DYLIB_PATH` may need to point at the ONNX Runtime library. — [open_clip_inference](https://docs.rs/crate/open_clip_inference/0.4.0)
- Other leads surfaced but not inspected: `arama` crate, `arcnem-ai/picvec`, `moyangzhan/mango-finder`, `sreerevanth/find`. — [arama](https://docs.rs/crate/arama/0.36.2), [picvec](https://github.com/arcnem-ai/picvec), [mango-finder README](https://raw.githubusercontent.com/moyangzhan/mango-finder/main/README.md), [find](https://github.com/sreerevanth/find)

### Inferences
- The precedent validates the planned shape (Tauri 2 + SQLite + ONNX Runtime) and suggests that at personal-library scale projects do not adopt a dedicated vector database; none of the inspected READMEs names one.
- Lap's GPL-3.0 licence and its LGPL/C dependency set are a reminder that the decode stack, not the ML stack, is where licence constraints enter.

### Gaps
- Lap's actual vector search implementation, CLIP variant, `ort` version and EP configuration would require reading its source (not done).
- The remaining projects (picvec, mango-finder, find, arama) were not opened; their stacks are unknown.
- No information found on how commercial local-first apps in this space ship GPU runtimes.
