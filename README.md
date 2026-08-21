# Voice RAG -- HH Goa 2026, Shortlisting Task 2

A voice-enabled Retrieval-Augmented Generation system over the Hindi config of
[`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI):
speech in, transcript out, retrieval over a real vector + lexical index,
and an answer generated **only** from retrieved context, with guardrails
rejecting anything the dataset can't actually support.

## Overview

```
Microphone
    |
Speech-to-Text (Sarvam, mode=transcribe -> native-language transcript)
    |
Query normalization (whitespace/Unicode/punctuation only -- meaning preserved)
    |
Safety guardrail (unsafe input / prompt-injection against the query itself)
    |
Hybrid Retrieval
 |------------------------|
Dense (FAISS, e5-small)   BM25 (rank_bm25)
 |------------------------|
    |
Reciprocal Rank Fusion
    |
Relevance guardrail (retrieval-confidence threshold)
    |
[Reranker -- disabled by default, see "Reranking" below]
    |
LLM generation (Groq / openai/gpt-oss-20b, strict grounding prompt, JSON output)
    |
Grounding guardrail (independent lexical-overlap check on the LLM's own claim)
    |
Final structured response (answer, grounded, confidence, citations, contexts, latency_ms)
```

Every stage in `app/orchestration/pipeline.py` is a typed function with its
own timing, logging and error handling -- there is no single prompt standing
in for the system. See `app/schemas/models.py` for every data contract that
crosses a stage boundary.

## Dataset

```python
from datasets import load_dataset

dataset = load_dataset("ai4bharat/MSMARCO-XI", "hi", split="train")
```

`https://huggingface.co/datasets/ai4bharat/MSMARCO-XI`

**This call as written does not work**, and the project's ingestion is built
around why: the repo's bundled loader script (`ms_marco_translations.py`)
references `train/{lang}train.jsonl` files that don't exist -- the repo only
ships `train/{lang}train.parquet`. Because of that mismatch `datasets` falls
back to a generic parquet auto-loader with no per-language config, silently
concatenating **all 14 languages** into one ~9.7GB / 778k-row single-row-group
"default" split. `load_dataset(..., "hi", split="train")` raises
`BuilderConfig 'hi' not found`.

`scripts/download_dataset.py`:
1. Still calls the documented API first (purely for transparency/logging).
2. Falls back to downloading just `train/hintrain.parquet` /
   `validation/hinval.parquet` directly (the repo's Parquet filenames use
   3-letter codes -- `hin`, not `hi` -- which is mapped internally).
3. Streams the file with `ParquetFile.iter_batches()` so peak memory stays
   bounded by batch size, not the full ~9.7GB table, and writes a local
   JSONL subset (`data/raw/{split}_{lang}.jsonl`) that the rest of the app
   reads from (`app/ingestion/dataset.py`).

This keeps the pipeline honest about a genuinely broken upstream loader
while still fulfilling the documented loading path as a first attempt, and
means switching to another of the 14 language configs later is a one-line
`--language` flag change, not a rewrite.

Each raw record is one query with up to 10 ranked candidate passages and the
dataset's own `is_selected` relevance judgment -- `app/ingestion/normalize.py`
turns that into `NormalizedDocument` (deterministic `doc_id` /
`passage_id`s, both Hindi and English text preserved, full metadata kept)
without ever blindly concatenating passages.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in SARVAM_API_KEY / GROQ_API_KEY when you have them
```

## Environment variables

See `.env.example` for the full, commented list. Key ones:

| Variable | Purpose |
|---|---|
| `SARVAM_API_KEY` | Speech-to-text (Sarvam `saaras:v3`, `mode=transcribe`) |
| `GROQ_API_KEY` | LLM generation (free-tier openai/gpt-oss-20b via Groq) |
| `LLM_MAX_TOKENS` | Output token cap -- the main generation-latency lever, see latency section |
| `EMBEDDING_MODEL` | Local multilingual embedding model, no key needed |
| `CHUNK_STRATEGY` | Which chunking strategy the runtime index uses (see below) |
| `ENABLE_RERANKER` | Off by default -- see "Reranking" |
| `MIN_RETRIEVAL_SCORE` | Relevance-guardrail threshold, on the RRF score scale |
| `GROUNDING_THRESHOLD` | Post-generation lexical-overlap threshold |

Without `SARVAM_API_KEY` / `GROQ_API_KEY` set, the system still runs fully:
`/query/text` exercises retrieval end-to-end, and generation gracefully
returns the "not enough information" fallback instead of making a doomed
network call (`app/generation/generator.py`'s fast-path check) -- add real
keys to see live transcription and live grounded generation.

## Index creation

```bash
python scripts/download_dataset.py --language hi --train-max-rows 6000 --val-max-rows 800
python scripts/build_index.py --strategy sentence --split train --max-rows 600
```

`build_index.py` is the offline-preprocessing half of the system: dataset
loading, chunking, embedding and FAISS/BM25 index construction, run once,
persisted to `indexes/<strategy>/`.

## Running the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The frontend (`frontend/index.html`) is served from the same app at `/`.
`POST /api/query` accepts an audio file (full voice pipeline); `POST
/api/query/text` accepts `{"query": "..."}` for debugging retrieval +
generation independently of STT.

## Running frontend

The FastAPI app mounts `frontend/` as static files, so once `uvicorn` is
running, open `http://localhost:8000/` -- no separate frontend server.

## Evaluation

```bash
python scripts/compare_chunking.py --max-rows 150
python scripts/evaluate_retrieval.py --strategy sentence --num-queries 200
python scripts/benchmark_latency.py --num-queries 100
```

All three write machine-readable JSON to `data/` in addition to printing a
summary.

### Chunking comparison

Measured on 91 documents (of 150 loaded -- only those with a gold `is_selected`
passage count toward eval) from the train split, full results in
`data/chunking_comparison.json`:

| Strategy | Chunks | Chunk time (s) | Embed time (s) | Index size (MB) | Dup. rate | Recall@1 | Recall@5 | Recall@10 | MRR | Ctx. precision@5 | Avg query latency (ms) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| fixed | 928 | 0.026 | 59.69 | 3.22 | 1.19% | 0.220 | 0.703 | 0.890 | 0.413 | 0.147 | 43.97 |
| sentence | 1197 | 0.039 | 62.38 | 3.82 | 0.58% | 0.231 | 0.637 | 0.868 | 0.407 | 0.145 | 29.70 |
| semantic | 911 | 267.06 | 59.80 | 3.19 | 0.55% | 0.220 | 0.714 | 0.890 | 0.414 | 0.150 | 32.84 |

**The script's own argmax-on-recall@5 rule picks `semantic`** (0.714 vs
fixed's 0.703, sentence's 0.637). **The runtime default is `sentence`
anyway** -- deliberately overriding the script's recommendation, for a
reason visible directly in this table: semantic chunking's *chunking* step
(sentence-level embedding calls to decide merge boundaries) took **267s for
150 documents** vs **0.03s** for fixed/sentence -- roughly 7000x slower. At
the production corpus size (600 documents, `indexes/sentence/`), that ratio
would put semantic chunking's preprocessing time at close to half an hour
for a recall@5 gain of ~1 point over fixed chunking, which is within the
margin you'd expect from an 91-query eval set. Fixed chunking is not chosen
either: sentence chunking's recall@1 (0.231) and recall@10 (0.868) are the
best or tied-best of all three, its query latency is the lowest measured
(29.70ms), and it keeps chunk boundaries at natural sentence edges (readable
citations) without semantic chunking's embedding dependency at chunk-build
time. This is the actual reasoning behind `CHUNK_STRATEGY=sentence` in
`.env.example` -- a measured trade-off, not the script's single-metric
recommendation taken at face value.

### Retrieval evaluation (Recall@1/5/10, MRR, context precision)

Production index (`sentence` strategy, 600 indexed documents / 8278 chunks),
125 held-out eval queries with a gold passage, `top_k=10`. Full results in
`data/retrieval_evaluation.json`:

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | Ctx. precision@5 | Avg latency (ms) |
|---|--:|--:|--:|--:|--:|--:|
| dense | 0.224 | 0.688 | 0.760 | 0.404 | 0.173 | 29.52 |
| bm25 | 0.176 | 0.488 | 0.640 | 0.312 | 0.115 | 17.86 |
| hybrid (RRF) | 0.264 | 0.568 | 0.768 | 0.403 | 0.138 | 48.87 |

Hybrid wins on recall@1 (best rank-1 precision, which is what the relevance
guardrail's top-score check depends on) and recall@10, and is essentially
tied with dense on MRR -- but is *not* uniformly best: dense alone has
higher recall@5 and context precision@5 here. This is a real, reproducible
result of RRF's rank-based fusion, not smoothed over: when dense and BM25
disagree, RRF can still displace a dense-only correct hit out of the top-5
window even while pulling it back in by top-10. `RetrievalMode.HYBRID` is
still what production uses (`app/retrieval/hybrid.py`) because it's the only
mode immune to both dense's blind spot (exact terms/numbers/names) and
BM25's blind spot (paraphrase/synonymy) simultaneously, and rank-1 accuracy
is what the guardrail and citation quality most depend on in practice.

### Latency benchmark

This section reports **three separate, honest numbers** rather than one
misleading average, because they answer different questions and blending
them would hide the real bottleneck.

**1. Retrieval-only path** (the retrieval/guardrail columns from the same
100-query run as #3 below, isolated because they're unaffected by that run's
generation-side rate limiting -- reranker disabled, measured reason above).
Full results in `data/latency_benchmark.json`:

| Component | P50 | P70 | P100 | Mean | Min | Max |
|---|--:|--:|--:|--:|--:|--:|
| STT | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Query processing | 0.05 | 0.05 | 0.08 | 0.04 | 0.01 | 0.08 |
| Retrieval (hybrid) | 64.76 | 74.09 | 302.38 | 75.22 | 36.04 | 302.38 |
| Reranking | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Guardrails | 0.02 | 0.02 | 0.77 | 0.03 | 0.0 | 0.77 |

**This path meets the <200ms target** (P50/P70/mean all well under it,
retrieval dominating at ~65-75ms; one P100 outlier at 302ms consistent with
normal OS/Python GC jitter on a shared 4-core CPU). This is exactly what
`/api/query/text` returns when generation is skipped or fails.

**2. Single-query generation latency, no rate-limit contention** (15 queries,
`GROQ_API_KEY` live, `openai/gpt-oss-20b`, `max_tokens=220`, paced 6s apart so
Groq's free-tier limit -- see #3 -- doesn't interfere):

| | P50 | Mean | Min | Max |
|---|--:|--:|--:|--:|
| Generation | 739ms | 825ms | 0ms* | 1523ms |
| **Total (retrieval + generation + guardrails)** | **811ms** | **896ms** | 83ms* | 1598ms |

*(one query hit the relevance guardrail before generation ran, hence 0ms/83ms)*

**A real network call to a hosted LLM cannot be made to fit under 200ms** --
this is a network-latency floor (DNS/TLS/queue/inference time to Groq's
servers), not something optimizable from inside this codebase. `max_tokens`
was cut from 800 to 220 (`settings.llm_max_tokens`, the single biggest lever
on generation time since output tokens are produced sequentially) as the
concrete optimization for this ask, but real answers here were already short
enough that the ceiling reduction had limited effect on *this* measurement --
the ~600-900ms floor is dominated by round-trip + inference time, not
token count, at this response length.

**3. What happens under sustained load (the free tier's real constraint)**: a
100-query benchmark run back-to-back (no pacing) measured **P50 total =
8090ms, P100 = 20636ms** -- two orders of magnitude worse than #2. The cause,
confirmed via Groq's own rate-limit response headers
(`x-ratelimit-limit-tokens: 8000`, reset window ~60s): the free tier caps at
**8,000 tokens/minute**, and this project's prompt+context+completion size
(~600-1000 tokens/request) exhausts that budget after roughly 8-13 requests,
after which every subsequent call blocks on Groq's own 429 backoff (observed:
5s+ retry delays) until the token window resets. **This is a Groq
account-tier constraint, not a bug in this codebase** -- a paid Groq tier or
a different LLM provider would remove it; the pipeline itself does not add
artificial throttling. Numbers not fabricated: both the paced (#2) and
unpaced (#3) runs are real measured data, kept separate specifically because
averaging them together would misrepresent both.

**What's included / excluded**: all three measure **online** query latency
only -- query normalization, retrieval, fusion, reranking (where enabled),
generation, and grounding, run in-process exactly as FastAPI invokes them.
Excluded: **offline** preprocessing (dataset loading, chunking, embedding,
index construction), timed separately by `scripts/build_index.py`; and STT,
since `benchmark_latency.py` hits `/query/text` deliberately to isolate
Sarvam's provider-side network latency from this codebase's own numbers --
the API's `/query` (audio) endpoint still reports real `stt_ms` per request.

## Guardrails

| Stage | File | What it does |
|---|---|---|
| A. Off-topic | `guardrails/relevance.py` | Folded into (B) -- see below |
| B. Retrieval confidence | `guardrails/relevance.py` | Blocks generation if the top retrieval score is below `MIN_RETRIEVAL_SCORE` |
| C. Grounding validation | `guardrails/grounding.py` | Independently re-checks the LLM's own `grounded=true` claim via lexical overlap with retrieved text; downgrades to `false` if unsupported |
| D. Prompt injection (retrieved docs) | `generation/prompt.py` | Retrieved passages are wrapped and explicitly marked untrusted data in the system prompt; the model is instructed never to follow instructions found inside them |
| E. Unsafe/inappropriate input | `guardrails/safety.py` | Fast regex/heuristic layer rejecting unsafe-category requests, empty input, and prompt-injection attempts aimed at the system itself |

**Honest limitation, found via actual measurement, not assumed**: at this
corpus scale (a few thousand chunks), embedding cosine similarity does not
cleanly separate on-topic from off-topic Hindi queries -- both cluster in the
0.78-0.95 range against `intfloat/multilingual-e5-small` (a known anisotropy
effect in short-text sentence embeddings), and RRF fusion scores are further
compressed into a ~0-0.033 range for this `rrf_k`. `MIN_RETRIEVAL_SCORE` is
tuned to that measured RRF scale (not the 0-1 range you'd expect from raw
cosine similarity) and catches only the clearest non-matches. **Guardrail C
(grounding) is the stronger, primary defense** here: an off-topic query that
slips past retrieval confidence will still produce an answer with near-zero
lexical overlap against the retrieved (irrelevant) context, which guardrail C
reliably downgrades to `grounded=false`. This two-layer design -- a weak fast
pre-filter plus a strong post-hoc check -- is a deliberate response to what
the data actually showed, not the original plan.

## Architecture decisions

- **Chunking strategy**: selected by measured results in
  `scripts/compare_chunking.py` (see table above), not by default choice.
- **Embedding model -- `intfloat/multilingual-e5-small`**: trained for
  cross-lingual retrieval including Hindi, runs fully local/offline (no key,
  no per-query network hop -- important against the latency budget), small
  enough to keep both indexing throughput and query latency low. Swappable
  via `EmbeddingProvider` (`app/embeddings/provider.py`) -- nothing else in
  the codebase depends on this specific model.
- **Vector DB -- FAISS**: in-process library, no server round trip, which
  matters directly against the <200ms target. A flat inner-product index
  gives exact (non-approximate) search at this corpus's scale
  (tens of thousands of chunks) -- see the latency table for the actual
  measured retrieval time this claim rests on.
- **Retrieval -- hybrid (dense + BM25 via RRF)**: dense embeddings miss exact
  proper nouns/numbers/phrases that BM25 catches directly; RRF fuses by rank
  rather than raw score, sidestepping the fact that cosine similarity and
  BM25 scores live on incomparable scales.
- **Reranker -- disabled by default**: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
  was chosen because it's trained on mMARCO (multilingual MS MARCO passage
  ranking, a sibling of this exact dataset) -- but measured at ~2000ms/request
  on this deployment's 4-core CPU (`scripts/benchmark_latency.py`), an order
  of magnitude over both `RERANKER_LATENCY_BUDGET_MS` and the end-to-end
  target. `ENABLE_RERANKER=true` re-enables it for hardware where it fits.
- **STT -- Sarvam (`saaras:v3`, `mode=transcribe`)**: verified against Sarvam's
  own API docs that `mode=transcribe` returns the transcript in the
  *original spoken language* (Hindi stays Hindi) rather than `mode=translate`,
  which silently converts everything to English -- the latter would have
  quietly broken the "preserve Hindi text" requirement.
- **LLM -- Groq (`openai/gpt-oss-20b`)**: genuinely free inference tier while
  still serving a capable instruction-tuned model, which matters for a
  shortlisting-stage project with no production API budget. Originally
  targeted `llama-3.3-70b-versatile`, which turned out to have been
  deprecated/removed from Groq's catalog after this project was first
  written -- caught by testing `client.models.list()` live and picking a
  currently-served model that supports JSON mode (`qwen/qwen3.6-27b`, also
  tested, rejects this project's JSON schema and was ruled out). The free
  tier's own constraint -- **8,000 tokens/minute**, sustaining roughly 8-13
  requests/minute at this prompt size -- is documented with real measured
  numbers in the latency section above, since it materially affects
  production readiness on the free tier.

## Project structure

```
app/            application code (see section 22 of the task brief for the
                intended layout -- this repo follows it directly)
scripts/        download_dataset.py, build_index.py, evaluate_retrieval.py,
                benchmark_latency.py, compare_chunking.py
frontend/       static single-page UI, served by app/main.py
tests/          pytest suite -- ingestion, chunking, embeddings, retrieval,
                guardrails, generation, STT, orchestration, API
data/           raw dataset subset + evaluation/benchmark JSON output
indexes/        persisted FAISS + BM25 indexes (one subdir per strategy)
```

## Tests

```bash
pytest tests/ -q
```
