# retrieval-bench — PLAN

Status: planning only. No code written, no packages installed, no datasets downloaded.
Date: 2026-12-09. "unverified" = could not be confirmed from a primary source in this phase.

## 0. Environment findings (read-only checks)

| Item | Finding |
|---|---|
| OS | Windows 11 Home (10.0.26300), PowerShell 5.1 + Git Bash |
| Python | 3.12.4 (system), satisfies CLAUDE.md "3.11+" |
| `uv` | **NOT installed** (latest on PyPI: 0.13.13; pin in M1) |
| `git` | 2.45.2 installed; **directory is not a git repo yet** (CLAUDE.md needs commit hash per run, so `git init` in M1) |
| `make` | **NOT installed** (CLAUDE.md specifies `make eval`) |
| Network | PyPI 200, huggingface.co 200, BEIR host (public.ukp.informatik.tu-darmstadt.de, scifact.zip, 2.8 MB) 200. All reachable. |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8188 MiB VRAM, driver 617.42 (via nvidia-smi) |
| CPU / RAM | i7-13650HX, 23.7 GB RAM |
| Disk | **C: 13.0 GB free** of 255 GB, tight. Budget in section 7. |

Blockers: none hard. Gaps to resolve in M1: no `uv`, no `make`, no git repo, low disk.

## 1. Goal and success criteria

Goal: reproducible benchmark of BM25, dense, hybrid and reranked retrieval on BEIR SciFact and FiQA.

Done means (all measurable):
1. `make eval` (or documented equivalent) runs SciFact end to end from a clean checkout and writes `results/<timestamp>/` with config copy, seed, git hash.
2. All 26 runs in section 6 complete; `results/latest.md` has nDCG@10, Recall@100, MRR@10, plus p50/p95/mean latency (index and query separately).
3. Metrics pass hand-computed tests (section 5); `pytest -q`, `ruff check .`, `mypy src tests` all clean.
4. BM25 SciFact nDCG@10 and bge-small SciFact/FiQA nDCG@10 land within ±1.5 points of published reference numbers (BEIR leaderboard / MTEB, to be looked up in M4; unverified now). A larger gap blocks the milestone.
5. README numbers match `results/latest.md` exactly; "better than" claims only where gap > seed spread (and paired-bootstrap CI excludes 0).

## 2. Scope

| v1 (in) | Deferred |
|---|---|
| Datasets: SciFact, FiQA (test splits) | Other BEIR sets, non-English |
| Methods: BM25, dense (bge-small-en-v1.5), hybrid (RRF), BM25→rerank, hybrid→rerank (bge-reranker-base) | Learned sparse (SPLADE), fine-tuning, query rewriting |
| nDCG@10, Recall@100, MRR@10, latency | Web UI, auth, deployment (CLAUDE.md out-of-scope) |
| YAML configs, caching, results folders | Approximate indexes (HNSW), multi-GPU, quantization |

## 3. Architecture

```
src/retrieval_bench/
  config.py        # load/validate YAML -> dataclasses
  data.py          # ONLY place that loads corpus/queries/qrels; splits
  metrics.py       # ndcg@k, recall@k, mrr@k (hand-written, tested)
  cache.py         # key = hash(model, dataset, relevant cfg, CACHE_VERSION)
  timing.py        # p50/p95/mean for index vs query
  retrievers/
    base.py        # Retriever ABC: index(corpus), search(queries, k)
    bm25.py        # bm25s
    dense.py       # sentence-transformers + flat exact search; CACHE_VERSION here
    hybrid.py      # RRF over two Retrievers
    rerank.py      # wraps any Retriever + cross-encoder; same interface
  runner.py        # config -> data -> retriever -> metrics -> results dir
  report.py        # aggregate runs -> results/latest.md + summary chart
configs/           # scifact.yaml, fiqa.yaml, methods/*.yaml
tests/
```

Retriever interface (per CLAUDE.md): `index(corpus: Mapping[str, Doc]) -> None`; `search(queries: Mapping[str, str], k: int) -> dict[str, list[tuple[str, float]]]`. Rerank and hybrid are composites that themselves implement this interface, so the runner treats every method identically.

Data flow:
```
configs/*.yaml -> config.py -> data.py (corpus, queries, qrels)
   -> retriever.index(corpus)  [timed; cache lookup for embeddings/index]
   -> retriever.search(queries, k=100)  [timed per query]
   -> metrics.py vs qrels -> results/<ts>/{config.yaml, seed, git_hash, run.json}
   -> report.py -> results/latest.md + chart
```

## 4. Milestones (ordered)

| # | Deliverable | Proof | Effort |
|---|---|---|---|
| M1 | Scaffold: `git init`, uv project, pinned deps, ruff/mypy/pytest config, Makefile + cross-platform entry point, `.gitignore` (`.cache/`, results), CUDA torch check | `uv sync` clean; `pytest -q`, `ruff`, `mypy` pass on stub tests; `torch.cuda.is_available()` recorded | 2 h |
| M2 | `data.py` + `metrics.py` | Counts match section 8 table for SciFact/FiQA; metric tests vs hand-computed examples (section 5) | 3 h |
| M3 | BM25 retriever + `runner.py` + results folder writer | SciFact BM25 nDCG@10 within ±1.5 of reference; results folder has config/seed/hash | 3 h |
| M4 | Dense retriever with cache (versioned) | Cold vs warm run: warm skips encoding; changing cache version or model busts cache (test); SciFact nDCG@10 near reference | 4 h |
| M5 | Hybrid RRF + tuning of fusion on train/dev split only | Unit test for RRF on toy ranks; tuned values logged; test split untouched during tuning | 2 h |
| M6 | Cross-encoder reranker (composite) | Toy test: reranker reorders but never adds docs; SciFact rerank beats first stage; latency measured per query | 3 h |
| M7 | Full matrix runner (seeds), latency stats, `report.py`, `latest.md`, chart, paired bootstrap | 26 runs complete; report regenerates from results dir; no hand-edited numbers | 4 h |
| M8 | README (results, "Design decisions"), final check | README numbers diff-checked against `latest.md`; clean-checkout run of `make eval` | 2 h |

Total engineering effort: **~23 h** (excludes compute wall-clock, which is unmeasured until M4/M6).

## 5. Metric plan

| Metric | Definition | Implementation |
|---|---|---|
| nDCG@10 (primary) | Linear gain (rel), log2(rank+1) discount, ideal from qrels with rel>0; queries without relevant docs excluded, matching BEIR/trec_eval | Own numpy code in `metrics.py` |
| Recall@100 | relevant retrieved in top 100 / total relevant | same |
| MRR@10 | 1/rank of first relevant in top 10, else 0 | same |

Verification:
- (a) Hand-computed fixtures in `tests/test_metrics.py`. Example: ranking [d1 rel=1, d2 rel=0, d3 rel=1], qrels {d1:1, d3:1, d4:1}. DCG = 1 + 0.5 = 1.5; IDCG = 1 + 0.6309 + 0.5 = 2.1309; nDCG@10 = 0.7039; Recall = 2/3; MRR = 1.0. Written in tests as literals computed on paper.
- (b) Edge cases: no relevant docs, ties, k > list length, graded qrels (0/1/2).
- (c) Optional dev-only cross-check against `pytrec-eval-terrier` (a win/cp312 wheel exists on PyPI, v0.5.11) on a real run; agreement to 1e-6 expected.
- Write the test first when any metric changes (CLAUDE.md).

## 6. Experiment matrix

| Method | Seeds | SciFact | FiQA | Runs |
|---|---|---|---|---|
| BM25 (bm25s) | 1 (deterministic) | 1 | 1 | 2 |
| Dense (bge-small) | 3 | 3 | 3 | 6 |
| Hybrid RRF (BM25+dense) | 3 | 3 | 3 | 6 |
| BM25 → rerank | 3 | 3 | 3 | 6 |
| Hybrid → rerank | 3 | 3 | 3 | 6 |
| **Total** | | | | **26** |

Caveat: inference is near-deterministic, so seed spread will mostly reflect GPU nondeterminism and batching. To make "better than" claims meaningful, M7 adds paired bootstrap CIs over queries (seeded). The 3-seed rule from CLAUDE.md is still honored.

## 7. Risks and mitigations

| # | Risk | Mitigation | Fallback |
|---|---|---|---|
| 1 | Download failure (UKP host, HF) | Verify md5 from BEIR README; retry with backoff; keep zips under `.cache/` | `beir/*` via `ir_datasets`; HF `BeIR/scifact`, `BeIR/fiqa` mirrors (parquet) |
| 2 | Slow CPU inference if CUDA torch fails | Detect device at start, log it; batch size from config | Subsample FiQA only for smoke tests (never for reported numbers); lower rerank depth on CPU |
| 3 | Label noise / sparse qrels (SciFact "not enough info" queries; FiQA queries are titles only) | Document in README; report as caveat; don't over-interpret absolute numbers | None needed; do not alter qrels |
| 4 | Dependency conflicts (torch CUDA wheels, numba for bm25s, `beir` pulls sentence-transformers and datasets) | Pin everything in `uv.lock`; use `beir` only if it installs cleanly | Skip `beir` pkg: download zip + parse jsonl/tsv ourselves |
| 5 | Cache invalidation bugs | Key = hash(model, dataset, cfg fields, `CACHE_VERSION`); test that each field busts the key; store key inside cache file | `--no-cache` flag and delete `.cache/` |
| 6 | Reranker latency (top-100 x 648 FiQA queries = 64,800 pairs/run, x3 seeds x2 reranked methods) | fp16 on GPU; rerank depth in config; measure real throughput in M6 | Cut depth to 20-50; run seeds sequentially in background; report depth explicitly |
| 7 | Disk: 13 GB free | HF_HOME and `.cache` inside project; CUDA torch is a few GB (unverified); models 0.13 GB + 1.06 GB; datasets tens of MB zipped | CPU torch; clean pip/uv caches |
| 8 | Test-split leakage during tuning | RRF k / fusion weights tuned on train/dev only | n/a |
| 9 | Windows quirks (no `make`, long paths, HF cache symlinks) | Makefile plus `uv run retrieval-bench eval` equivalent | n/a |

## 8. Dataset and model facts (sources)

| Item | Value | Source |
|---|---|---|
| SciFact (`scifact`) | corpus ~5.2K (5,183 per BEIR paper, unverified exactly, verify in M2); test queries 300; test qrels 339 (BEIR resources paper); train queries 809 in ir_datasets | [ir-datasets beir](https://ir-datasets.com/beir.html), [BEIR README](https://github.com/beir-cellar/beir), [arXiv 2306.07471](https://arxiv.org/pdf/2306.07471) |
| FiQA-2018 (`fiqa`) | corpus ~57-58K (57,638 per BEIR paper, unverified); test 648 queries, dev 500, train ~5.5K; test qrels 1,706 (unverified, verify in M2) | [ir-datasets beir](https://ir-datasets.com/beir.html), [BEIR README](https://github.com/beir-cellar/beir) |
| Dataset license | HF cards list `cc-by-sa-4.0` for BeIR/scifact and BeIR/fiqa. Upstream licenses may differ (unverified) | [HF BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact), [HF BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) |
| Download hosts | BEIR zips with md5: scifact `5f7d1de60b170fc8027bb7898e2efca1`, fiqa `17918ed23cd04fb15047f73e6c3bd9d9`; ir_datasets IDs `beir/scifact/test`, `beir/fiqa/test` | BEIR README; ir-datasets |
| Packages | `beir` 2.2.0 (2025-06-04, Apache-2.0); `ir_datasets` 0.6.3; `bm25s` 0.3.17; `pytrec-eval-terrier` 0.5.11 (all to be pinned in M1) | PyPI JSON API |
| `BAAI/bge-small-en-v1.5` | MIT; model.safetensors 127 MB; rev `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; param count unverified | [HF API / model card](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| `BAAI/bge-reranker-base` | MIT; model.safetensors 1,061 MB; rev `2cfc18c9415c912f9d8155881c133215df768a70`; param count unverified | [HF API / model card](https://huggingface.co/BAAI/bge-reranker-base) |
| Known issues | SciFact keeps "not enough info" queries (effectively noisy); FiQA queries are post titles only; SciFact has few judgments. No loader deprecation notice found (unverified, one search only). BEIR manually filled missing judgments only for TREC-COVID. | [Rank1, arXiv 2502.18418](https://arxiv.org/pdf/2502.18418); [BEIR paper](https://arxiv.org/pdf/2104.08663v4); [arXiv 2306.07471](https://arxiv.org/pdf/2306.07471) |
| Split caveat | SciFact has train/test only, no dev. FiQA has train/dev/test | BEIR README |

## 9. Design decisions

| Decision | Choice | Reason |
|---|---|---|
| BM25 library | `bm25s` over `rank_bm25` | Faster on 58K docs, sparse-matrix scoring; `rank_bm25` scores all docs per query in Python (slow). Speed claim unmeasured; confirm in M3 |
| BM25 params | k1=1.5, b=0.75 start; tune on train/dev only | Conventional defaults; avoid test tuning |
| Data loader | `beir` zip + md5 behind own thin wrapper in `data.py`; own parser if install conflicts | Same files as published BEIR numbers; checksum available |
| Metrics | Hand-written numpy, cross-checked vs pytrec_eval | CLAUDE.md requires hand-computed tests; no C-ext risk in core |
| Dense index | Flat exact (normalized embeddings, inner product) | 58K x 384 dims is tiny; exact search removes ANN recall as a confound; HNSW deferred |
| Query prefix for bge | Model-card query instruction for queries, none for docs; set in config | Recommended by model card (confirm in M1) |
| RRF k | 60, from config; sensitivity check on dev/train | Common literature default; simplest |
| Fusion candidate depth | Top-100 from each retriever | Matches Recall@100 reporting |
| Rerank depth | 100 (GPU), configurable | Matches Recall@100; see Q5 |
| Reranker max length | 512 tokens (confirm in M6), truncate docs | Simple, documented |
| Tuning split | FiQA: dev. SciFact: train queries | Obeys CLAUDE.md "never tune on test" |
| Dtype | fp16 for reranker on GPU; fp32 for cached embeddings | Speed vs reproducibility |
| Seeds | Control torch/numpy, batch order, bootstrap | Required by config |
| Task runner | Makefile + `uv run` command | `make` not installed on Windows |

## 10. Open questions (defaults if no answer)

1. **Install `uv`?** Not present. Default: `pip install --user uv` in M1 (CLAUDE.md mandates uv).
2. **`make` on Windows?** Not present. Default: ship a Makefile plus `uv run retrieval-bench eval` as the canonical command; don't install make.
3. **CUDA PyTorch (a few GB) with only 13 GB free?** Default: yes, install CUDA build, keep HF_HOME and `.cache` inside the project, stop if free space < 4 GB.
4. **SciFact has no dev split. Tune on its train queries?** Default: yes (809 train queries); FiQA tunes on dev.
5. **Rerank depth 100 for all reranked runs (costly on FiQA)?** Default: 100 on GPU; if measured throughput pushes the matrix past ~2 h wall-clock, drop to 50 and document.

## 11. What was and wasn't verified
- Checked live: tool availability, host reachability, HF model licenses/sizes/revisions, PyPI versions, ir-datasets query counts (doc counts only approximate), GPU VRAM.
- Unverified: exact corpus counts, FiQA qrels count, parameter counts, bge query prefix and 512-token limit, reference nDCG numbers, loader deprecation, upstream dataset licenses.
