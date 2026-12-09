# CLAUDE.md — retrieval-bench

## Project purpose
Benchmark retrieval strategies (BM25, dense, hybrid, reranked) on BEIR datasets. Results must be reproducible and honest. The numbers come first; the narrative follows them.

## Stack and tooling
- Python 3.11+, managed with `uv`. Add dependencies with `uv add`, never by editing lockfiles by hand.
- Lint and format: `ruff check .` and `ruff format .`
- Types: `mypy src tests` must pass with no new errors.
- Tests: `pytest -q`. All tests must pass before any commit.
- Full evaluation: `make eval` (runs SciFact end to end).

## Code conventions
- Type hints on all public functions. No bare `except:`.
- Retrievers implement the shared base class in `retrievers/base.py`: `index(corpus)` and `search(queries, k)`. Don't add a retriever that bypasses it.
- Keep corpus, query, and qrels handling in `data.py` only. No method should load data its own way, or comparisons become unfair.
- Metric code lives in `metrics.py` and is tested against hand-computed examples. If you change a metric, add or update a test first.
- Configs are YAML in `configs/`. Never hardcode dataset names, model names, or k values in source files.
- Seeds come from config. Every run writes the config copy, seed, and git commit hash into its `results/<timestamp>/` folder.

## Caching
- Embeddings and indexes are cached under `.cache/`. The cache key is a hash of the model name, dataset name, and relevant config fields.
- If you change how embeddings are computed, bump the cache version constant in `dense.py`.
- Never commit `.cache/` or large files under `results/` except `results/latest.md` and the summary chart.

## Evaluation rules
- Report nDCG@10 as the primary metric. Always report Recall@100 and MRR@10 alongside it.
- Report latency as p50, p95, and mean, measured separately for indexing and querying.
- Never tune hyperparameters on the test split. If a dataset has a dev split, use it for tuning and report the test split.
- Don't claim a method is better unless the difference is larger than the run-to-run variation. Run at least 3 seeds for the dense and reranked methods and report the spread.
- Results text in the README must match the numbers in `results/latest.md`. If they disagree, fix the text.

## Git and commits
- Commit after each working milestone, not at the end of the session.
- Commit messages: imperative mood, under 72 characters, with a short body when the change needs explaining.
- Don't commit with failing tests or lint errors.

## Working style
- When something is ambiguous, choose the simpler option, note the decision in the README under "Design decisions", and continue.
- If a dataset or model download fails, try the documented fallback first. Only stop if no fallback works, and then say exactly what failed.
- Don't invent results. If a run hasn't happened, say so.

## Out of scope for now
- Web UI, authentication, and deployment. Those come in a later phase.
- Non-English datasets.